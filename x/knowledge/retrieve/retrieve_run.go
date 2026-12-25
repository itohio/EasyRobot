// One query run: its candidate, chunk and document state and the cached store reads.

package retrieve

import (
	"cmp"
	"context"
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// cand is one candidate file.
type cand struct {
	id       knowledge.DocID
	doc      knowledge.Doc
	chunks   []*fusedChunk // fused chunks, best first after fuse()
	fused    float64       // best chunk + 0.3 × second
	bm25Rank int           // best lexical rank, 1-based; 0 when none
	exact    []string      // exact-match reasons
	boost    float64       // graph boost
	graphWhy []string
	weight   float64
	recency  float64
	status   float64
	// supersededBy lists candidates whose Props["supersedes"] name this one.
	supersededBy []knowledge.DocID
	score        float64
	sections     []section       // rendered sections (selected hits only)
	covered      map[string]bool // query terms matched by any of its chunks
}

// fusedChunk is one candidate chunk with its score in [0, 1].
type fusedChunk struct {
	id      knowledge.ChunkID
	doc     knowledge.DocID
	seq     int // first-seen order, for deterministic ties
	score   float64
	matched []string // nil when the chunk was not a lexical hit
}

type docEntry struct {
	doc knowledge.Doc
	ok  bool
}

// run holds the state of one Find call.
type run struct {
	r     *Retriever
	ctx   context.Context
	q     knowledge.Query
	f     knowledge.Filter
	terms []string
	cat   *catalog

	cands   map[knowledge.DocID]*cand
	chunks  map[knowledge.ChunkID]*fusedChunk
	docs    map[knowledge.DocID]docEntry
	docChs  map[knowledge.DocID][]knowledge.Chunk
	degrees map[knowledge.DocID]int
	near    map[knowledge.DocID]bool

	selected []*cand // candidates behind the returned hits, in order
}

func (x *run) find() ([]knowledge.Hit, error) {
	if err := x.lexical(); err != nil {
		return nil, err
	}
	if err := x.exact(); err != nil {
		return nil, err
	}
	x.fuse()
	if err := x.ctx.Err(); err != nil {
		return nil, err
	}
	if err := x.expand(); err != nil {
		return nil, err
	}
	ranked, err := x.aggregate()
	if err != nil {
		return nil, err
	}
	return x.hits(x.diversify(ranked))
}

func (x *run) getDoc(id knowledge.DocID) (knowledge.Doc, bool, error) {
	if e, ok := x.docs[id]; ok {
		return e.doc, e.ok, nil
	}
	d, ok, err := x.r.store.GetDoc(x.ctx, id)
	if err != nil {
		return knowledge.Doc{}, false, fmt.Errorf("retrieve: get doc %s: %w", id, err)
	}
	x.docs[id] = docEntry{d, ok}
	return d, ok, nil
}

// admit reports whether id is an indexed document passing the filter.
func (x *run) admit(id knowledge.DocID) (bool, error) {
	d, ok, err := x.getDoc(id)
	if err != nil || !ok {
		return false, err
	}
	return x.f.Match(d), nil
}

func (x *run) docChunks(id knowledge.DocID) ([]knowledge.Chunk, error) {
	if cs, ok := x.docChs[id]; ok {
		return cs, nil
	}
	cs, err := x.r.store.DocChunks(x.ctx, id)
	if err != nil {
		return nil, fmt.Errorf("retrieve: chunks of %s: %w", id, err)
	}
	cs = slices.Clone(cs)
	slices.SortFunc(cs, func(a, b knowledge.Chunk) int { return cmp.Compare(a.Ord, b.Ord) })
	x.docChs[id] = cs
	return cs, nil
}

func (x *run) cand(id knowledge.DocID) *cand {
	c, ok := x.cands[id]
	if !ok {
		c = &cand{id: id}
		x.cands[id] = c
	}
	return c
}

// addChunk records a chunk score in [0, 1], keeping the highest seen.
func (x *run) addChunk(id knowledge.ChunkID, doc knowledge.DocID, score float64, matched []string) {
	fc, ok := x.chunks[id]
	if !ok {
		fc = &fusedChunk{id: id, doc: doc, seq: len(x.chunks)}
		x.chunks[id] = fc
		c := x.cand(doc)
		c.chunks = append(c.chunks, fc)
	}
	fc.score = max(fc.score, score)
	if matched != nil && fc.matched == nil {
		fc.matched = matched
	}
}
