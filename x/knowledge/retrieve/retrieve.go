// Package retrieve implements knowledge.Retriever over any knowledge.Store:
// lexical (BM25, scored relative to the best hit) and exact (id, symbol,
// file name) candidates, expanded one hop over the link graph and two hops
// through shared ids, aggregated per file with priors (weight, relative
// recency, status, supersedes), diversified per folder, and returned with
// line spans, snippets and reasons.
package retrieve

import (
	"context"
	"fmt"
	"path"
	"regexp"
	"slices"
	"strings"
	"sync"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

const (
	defaultK          = 8
	maxK              = 30
	symbolPackageDocs = 20  // lexical hits whose packages qualify bare symbols
	secondChunkWeight = 0.3 // weight of a file's second-best chunk
	maxSections       = 3
	snippetRunes      = 160
	recencyGain       = 0.1 // recency prior span without recency intent
	recencyIntentGain = 0.3 // … when the query asks for the latest state
	recencyPool       = 20  // top dated candidates recency is ranked against
	statusPenalty     = 0.8
	maxTryTerms       = 5
	tryTermHits       = 3
	highMargin        = 1.5
	highCoverage      = 0.6
	lowCoverage       = 0.3
)

// Confidence levels reported in knowledge.Result.
const (
	High   = "high"
	Medium = "medium"
	Low    = "low"
)

// staleStatuses are Props["status"] values that demote a document.
var staleStatuses = []string{"done", "superseded", "archived", "deprecated"}

// recencyWords mark a query asking for the latest state of something.
var recencyWords = map[string]bool{
	"latest": true, "current": true, "currently": true, "newest": true, "recent": true, "recently": true,
	"now": true, "today": true, "supersede": true, "supersedes": true, "superseded": true,
}

// fileDate finds a YYYY-MM-DD or YYYY-MM date in a file name.
var fileDate = regexp.MustCompile(`(19|20)\d\d-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?`)

// Retriever answers queries against a knowledge.Store. It is safe for
// concurrent use.
type Retriever struct {
	store        knowledge.Store
	beta         float64
	candidates   int
	graphSeeds   int
	neighbors    int
	maxPerFolder int

	mu  sync.Mutex
	cat *catalog
}

var _ knowledge.Retriever = (*Retriever)(nil)

// Option configures a Retriever.
type Option func(*Retriever)

// WithBeta sets the graph boost factor β (default 0.3).
func WithBeta(beta float64) Option { return func(r *Retriever) { r.beta = beta } }

// WithCandidates sets how many lexical chunk hits are fused (default 100).
func WithCandidates(n int) Option { return func(r *Retriever) { r.candidates = n } }

// WithGraphSeeds sets how many top fused documents seed graph expansion
// (default 20).
func WithGraphSeeds(n int) Option { return func(r *Retriever) { r.graphSeeds = n } }

// WithNeighbors caps the graph neighbours boosted per seed (default 10).
func WithNeighbors(n int) Option { return func(r *Retriever) { r.neighbors = n } }

// WithMaxPerFolder caps hits from one parent directory (default 3).
func WithMaxPerFolder(n int) Option { return func(r *Retriever) { r.maxPerFolder = n } }

// New returns a Retriever over store.
func New(store knowledge.Store, opts ...Option) *Retriever {
	r := &Retriever{
		store:        store,
		beta:         0.3,
		candidates:   100,
		graphSeeds:   20,
		neighbors:    10,
		maxPerFolder: 3,
	}
	for _, o := range opts {
		o(r)
	}
	if r.candidates < 1 {
		r.candidates = 1
	}
	if r.maxPerFolder < 1 {
		r.maxPerFolder = 1
	}
	return r
}

// catalog is per-generation catalog data: the document count and the
// lower-cased base file name index used for exact file-name hits.
type catalog struct {
	gen    uint64
	docs   int
	byBase map[string][]knowledge.DocID
}

func (r *Retriever) catalog(ctx context.Context, gen uint64) (*catalog, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.cat != nil && r.cat.gen == gen {
		return r.cat, nil
	}
	c := &catalog{gen: gen, byBase: map[string][]knowledge.DocID{}}
	for d, err := range r.store.ListDocs(ctx) {
		if err != nil {
			return nil, fmt.Errorf("retrieve: list docs: %w", err)
		}
		c.docs++
		base := strings.ToLower(path.Base(string(d.ID)))
		c.byBase[base] = append(c.byBase[base], d.ID)
	}
	for _, ids := range c.byBase {
		slices.Sort(ids)
	}
	r.cat = c
	return c, nil
}

// Find answers q: lexical chunk hits scored relative to the best BM25 hit,
// exact candidates (id, symbol, file name) at the top chunk score, both
// filtered inside the store; graph boosts from the top documents and
// q.Near; per-file aggregation (best + 0.3 × second chunk + boost, ×
// Weight × relative recency × status/supersedes); exact hits first; folder
// diversity; then sections and confidence. An empty query without Near
// yields no hits.
func (r *Retriever) Find(ctx context.Context, q knowledge.Query) (knowledge.Result, error) {
	if err := ctx.Err(); err != nil {
		return knowledge.Result{}, err
	}
	gen, err := r.store.Generation(ctx)
	if err != nil {
		return knowledge.Result{}, fmt.Errorf("retrieve: generation: %w", err)
	}
	cat, err := r.catalog(ctx, gen)
	if err != nil {
		return knowledge.Result{}, err
	}
	res := knowledge.Result{Confidence: Low, Generation: gen, Docs: cat.docs}

	terms := token.Query(q.Text)
	if len(terms) == 0 && len(q.Near) == 0 {
		return res, nil
	}
	f := q.Filter
	f.Not = append(slices.Clone(q.Filter.Not), q.Near...)
	run := &run{
		r:       r,
		ctx:     ctx,
		q:       q,
		f:       f,
		terms:   terms,
		cat:     cat,
		cands:   map[knowledge.DocID]*cand{},
		chunks:  map[knowledge.ChunkID]*fusedChunk{},
		docs:    map[knowledge.DocID]docEntry{},
		docChs:  map[knowledge.DocID][]knowledge.Chunk{},
		degrees: map[knowledge.DocID]int{},
		near:    map[knowledge.DocID]bool{},
	}
	for _, id := range q.Near {
		run.near[id] = true
	}
	hits, err := run.find()
	if err != nil {
		return knowledge.Result{}, err
	}
	res.Hits = hits
	res.Confidence, res.TryTerms = run.confidence(hits)
	return res, nil
}
