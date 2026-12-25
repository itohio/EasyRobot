// Package ingest synchronises a knowledge.Store with a folder of Markdown
// and Go files.
//
// A Sync walks the folder (stat only; link resolution needs the complete
// name index and move detection the complete set of missing documents),
// compares each accepted file with the catalog (size and full-precision
// mtime, then sha256), and runs changed files through a bounded pipeline:
// N workers read, hash, chunk and resolve links; a single writer applies
// PutDoc/TouchDoc/MoveDoc. A new file whose hash equals a missing catalog
// document is a move: MoveDoc re-keys it (and inbound edges), then it is
// re-chunked at its new location. Remaining missing documents are deleted.
// When anything was added, moved or deleted, documents with unresolved
// links (Props[PropMissing]) and documents linking into deleted documents
// are re-resolved.
//
// Racy files (as in git): a file whose mtime is no older than 2 s before
// the Sync started may be rewritten within the same mtime tick after it
// was stat'ed, so its size and mtime cannot prove it unchanged later. Such
// documents are written with Props[propRacy] ("_racy"); a later Sync
// hashes them even when size and mtime match, and rewrites them without
// the marker once their mtime has left the window (counted as Unchanged,
// or Touched when the mtime moved).
//
// Relink recovery: before the first add, move or delete of a Sync commits,
// the Sync puts an "incomplete sync" marker document (DocID
// "<Scope>/.ingest-pending", or ".ingest-pending-<hash of root>" without a
// Scope; no chunks, no edges, Kind "ingest") and deletes it once the relink
// pass has finished without error. A Sync that finds its marker (the
// previous one stopped between a structural commit and the end of its
// relink pass) re-resolves the links of every document, so links again
// match a rebuild.
//
// Concurrency: Syncs of one Ingestor are serialised; a Sync waits for a
// running one to finish (and then usually finds nothing to do).
//
// Links: wikilinks with a "/" are paths from the root or the document's
// directory (with or without ".md"), then path suffixes; others match base
// names case-insensitively, preferring the same Doc.Scope, then fewest path
// segments, then lexical order. Markdown links are relative (or "/"
// root-relative), may omit ".md", may name a directory with index.md or
// README.md, and are dropped when they escape the root. A Markdown link
// whose path does not exist but whose base name has an accepted extension
// falls back to base-name resolution among other documents (never the
// linking document itself; same preference order, as vault tools do for
// moved files); such edges weigh 0.5 instead of 1 and are counted in
// Props[PropFuzzy], not in Props[PropMissing]. Links to files with an
// extension no chunker accepts (images) and self-links are dropped; other
// unresolved links become missing: nodes. A moved document's former paths
// are kept in Props[PropMovedFrom] and resolve to it when no real file
// matches, so links written against the old name keep following it. When
// documents are added, moved or deleted, documents with missing or fallback
// links are re-resolved, so a fallback edge moves to an exact match once the
// path exists.
//
// Walk rules: the directories .git, node_modules, .venv, vendor,
// _quarantine, _tmp and every dot-directory are skipped, as are
// Source.Exclude entries, symlinks to directories, files over the size cap,
// binary files (NUL in the first 8 KiB), files no chunker accepts and
// secret-named files (.env*, *.pem, *.key, *.creds, *.nk, id_rsa*,
// id_ed25519*, *.p12, *.keystore). File symlinks are followed only when
// their resolved target lies inside the (resolved) root and its base name
// is not secret-named; they are indexed under the link's own path, so an
// in-root link duplicates its target's content. .gitignore files are
// honoured per directory for the simple subset: names, path.Match globs,
// trailing "/" for directories, leading "/" (or an inner "/") anchoring,
// leading "**/" (any depth); negation ("!") and "**" elsewhere are
// unsupported. A directory that cannot be read, or a file that cannot be
// stat'ed, is reported in Report.Errors and its catalogued documents are
// kept.
//
// Shared stores: a Sync only deletes or moves documents this source owns
// (DocID under Scope; with an empty Scope, Doc.Path under Root). Scopeless
// sources sharing a store must not have overlapping relative paths: a file
// whose DocID is catalogued by another source (whose file still exists) is
// skipped and reported in Report.Errors as a DocID collision.
//
// Moves are decided after the pipeline in a fixed order (new documents by
// path; a missing twin with the same base name first), so the outcome does
// not depend on worker timing. When documents are added or moved, the
// documents linking to a namesake (same base name, or a moved document's
// former name) are re-resolved too, so incremental links match a rebuild.
//
// Secrets: before chunking, secret lines are blanked in the whole source
// (line count kept, so spans stay correct): a PEM private key (RSA, EC,
// OpenSSH, encrypted, PGP key block, …) from BEGIN to END as one span, and
// lines with known token formats (AWS key ids and secret keys, GitHub,
// GitLab, Slack tokens and webhooks, Stripe live keys, Google API keys,
// sk- keys, NATS seeds, JWTs), URLs with a password, or key/password/token
// assignments whose value has a part mixing letters and digits. Props whose
// "key: value" matches are dropped; a matching title or chunk heading crumb
// is replaced by the file's base name. The stored hash and size are those
// of the file.
//
// Report fields: Skipped counts accepted files dropped for size or binary
// content; SecretsDropped counts secret-named files, redacted secret spans
// and dropped props, a replaced title and chunks with replaced heading
// crumbs; Changed also counts unchanged files whose links were re-resolved
// to different targets (they are then not counted as Unchanged/Touched).
package ingest

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"maps"
	"path"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/chunk/golang"
	"github.com/itohio/EasyRobot/x/knowledge/chunk/md"
)

// Props keys owned by the ingestor.
const (
	// PropMissing holds the number of unresolved links of a document
	// (absent when every link resolved).
	PropMissing = "_missing"
	// propStale marks a document moved by MoveDoc whose re-chunk at the new
	// location has not been committed yet; the next Sync re-chunks it.
	propStale = "_stale"
	// PropMovedFrom lists, newline-separated, the former root-relative
	// paths of a document detected as moved; links to an old path or name
	// keep resolving to it when no real file matches.
	PropMovedFrom = "_moved_from"
	// PropFuzzy holds the number of Markdown links resolved only by the
	// base-name fallback (absent when none); their edges weigh 0.5.
	PropFuzzy = "_fuzzy"
	// propRacy marks a document whose mtime was inside the racy window when
	// it was written; its size and mtime cannot prove it unchanged.
	propRacy = "_racy"
)

const (
	defaultMaxSize = 1 << 20
	binarySniff    = 8 << 10
	// racyWindow: a file whose mtime is no older than this before the Sync
	// started is racy.
	racyWindow = 2 * time.Second
	// pendingName is the base name of the incomplete-sync marker document.
	pendingName = ".ingest-pending"
	// kindPending is the Doc.Kind of the marker document.
	kindPending = "ingest"
)

// Source describes a folder to ingest.
type Source struct {
	// Root is the folder to walk.
	Root string
	// Scope prefixes every DocID and becomes Doc.Scope; when empty, DocIDs
	// are root-relative and Doc.Scope is the first path segment ("" for
	// files directly under Root).
	Scope string
	// Exclude lists base names (path.Match globs) or slash path prefixes
	// relative to Root that are never walked.
	Exclude []string
	// Weights multiplies Doc.Weight by the first rule whose Prefix matches
	// the DocID at a path-segment boundary.
	Weights []WeightRule
}

// WeightRule scales the weight of documents under a DocID prefix.
type WeightRule struct {
	Prefix string
	Weight float32
}

// Option configures an Ingestor.
type Option func(*Ingestor)

// WithChunkers replaces the default chunkers (Markdown and Go). The first
// chunker accepting a path handles it.
func WithChunkers(c ...knowledge.Chunker) Option {
	return func(i *Ingestor) {
		if len(c) > 0 {
			i.chunkers = slices.Clone(c)
		}
	}
}

// WithMaxSize sets the file size cap in bytes (default 1 MiB).
func WithMaxSize(n int64) Option {
	return func(i *Ingestor) {
		if n > 0 {
			i.maxSize = n
		}
	}
}

// WithWorkers sets the number of read/hash/chunk workers (default
// GOMAXPROCS).
func WithWorkers(n int) Option {
	return func(i *Ingestor) {
		if n > 0 {
			i.workers = n
		}
	}
}

// Ingestor synchronises a store with a Source. It implements
// knowledge.Ingestor. It is safe for concurrent use; Syncs are serialised.
type Ingestor struct {
	mu       sync.Mutex // held for a whole Sync
	store    knowledge.Store
	src      Source
	scope    string
	chunkers []knowledge.Chunker
	maxSize  int64
	workers  int
	now      func() time.Time // racy-window clock; tests shift it
}

var _ knowledge.Ingestor = (*Ingestor)(nil)

// New returns an Ingestor writing src into store.
func New(store knowledge.Store, src Source, opts ...Option) *Ingestor {
	i := &Ingestor{
		store:    store,
		src:      src,
		chunkers: []knowledge.Chunker{md.New(), golang.New()},
		maxSize:  defaultMaxSize,
		workers:  runtime.GOMAXPROCS(0),
		now:      time.Now,
	}
	if s := path.Clean(filepath.ToSlash(src.Scope)); s != "." {
		i.scope = strings.Trim(s, "/")
	}
	for _, o := range opts {
		o(i)
	}
	return i
}

func (i *Ingestor) chunkerFor(rel string) knowledge.Chunker {
	for _, c := range i.chunkers {
		if c.Accepts(rel) {
			return c
		}
	}
	return nil
}

func (i *Ingestor) accepts(rel string) bool { return i.chunkerFor(rel) != nil }

func (i *Ingestor) docID(rel string) knowledge.DocID {
	return knowledge.DocID(path.Join(i.scope, rel))
}

func (i *Ingestor) docScope(rel string) string {
	if i.scope != "" {
		return i.scope
	}
	if seg, _, ok := strings.Cut(rel, "/"); ok {
		return seg
	}
	return ""
}

// kindOf names the document kind of a chunker: its Kind method when it has
// one, "md"/"go" for the built-in chunkers, else the file extension.
func kindOf(c knowledge.Chunker, rel string) string {
	switch c := c.(type) {
	case interface{ Kind() string }:
		return c.Kind()
	case *md.Chunker:
		return "md"
	case *golang.Chunker:
		return "go"
	}
	if ext := strings.ToLower(strings.TrimPrefix(path.Ext(rel), ".")); ext != "" {
		return ext
	}
	return "text"
}

// weight is 1, ×0.2 for generated files, × the first matching rule.
func (i *Ingestor) weight(id knowledge.DocID, props map[string]string) float32 {
	w := float32(1)
	if props["generated"] == "true" {
		w *= 0.2
	}
	for _, r := range i.src.Weights {
		p := strings.Trim(r.Prefix, "/")
		if p != "" && (string(id) == p || strings.HasPrefix(string(id), p+"/")) {
			w *= r.Weight
			break
		}
	}
	return w
}

// Sync walks the source once and brings the store up to date. Per-file
// problems are collected in Report.Errors; an unreadable root, a failing
// catalog listing or context cancellation abort the run with an error.
// Concurrent calls are serialised.
func (i *Ingestor) Sync(ctx context.Context) (knowledge.Report, error) {
	i.mu.Lock()
	defer i.mu.Unlock()
	start := time.Now()
	racyFrom := i.now().Add(-racyWindow)
	var rep knowledge.Report
	done := func(err error) (knowledge.Report, error) {
		rep.Duration = max(time.Since(start), 1)
		return rep, err
	}
	if err := ctx.Err(); err != nil {
		return done(err)
	}
	if i.src.Root == "" {
		return done(errors.New("ingest: empty source root"))
	}
	root, err := filepath.Abs(i.src.Root)
	if err != nil {
		return done(fmt.Errorf("ingest: source root: %w", err))
	}

	catalog, err := i.listCatalog(ctx)
	if err != nil {
		return done(err)
	}
	// The marker of an interrupted Sync is not a document of the source.
	marker := i.pendingDoc(root)
	_, pending := catalog[marker.ID]
	delete(catalog, marker.ID)

	w := walker{ing: i, root: root}
	if err := w.walk(ctx); err != nil {
		return done(err)
	}
	rep.SecretsDropped += w.secrets
	rep.Skipped += w.skipped
	rep.Errors = append(rep.Errors, w.errs...)

	s := i.newSyncState(&rep, root, racyFrom, marker, pending, catalog, w.entries)
	s.markMissing(&w)

	jobs := make([]job, len(w.entries))
	for k := range w.entries {
		jobs[k] = job{e: &w.entries[k]}
	}
	if err := s.run(ctx, jobs); err != nil {
		return done(err)
	}
	if err := s.settleMoves(ctx); err != nil {
		return done(err)
	}
	return done(s.finish(ctx, w.entries))
}

// listCatalog returns the store's documents by id.
func (i *Ingestor) listCatalog(ctx context.Context) (map[knowledge.DocID]knowledge.Doc, error) {
	catalog := make(map[knowledge.DocID]knowledge.Doc)
	for d, err := range i.store.ListDocs(ctx) {
		if err != nil {
			return nil, fmt.Errorf("ingest: list catalog: %w", err)
		}
		catalog[d.ID] = d
	}
	return catalog, nil
}

// newSyncState returns the state of a Sync over entries: a run that continues an interrupted one (pending) relinks
// everything, and the resolver knows the move history recorded in the catalog.
func (i *Ingestor) newSyncState(rep *knowledge.Report, root string, racyFrom time.Time, marker knowledge.Doc, pending bool, catalog map[knowledge.DocID]knowledge.Doc, entries []entry) *syncState {
	s := &syncState{
		ing:        i,
		rep:        rep,
		root:       root,
		racyFrom:   racyFrom,
		marker:     marker,
		pending:    pending,
		fullRelink: pending,
		catalog:    catalog,
		movedFrom:  make(map[knowledge.DocID][]string),
		moves:      make(map[knowledge.DocID][]string),
		written:    make(map[knowledge.DocID]written),
		outcome:    make(map[knowledge.DocID]outcome, len(entries)),
		missing:    make(map[knowledge.DocID]bool),
		byHash:     make(map[[32]byte][]knowledge.DocID),
	}
	for id, d := range catalog {
		if v := d.Props[PropMovedFrom]; v != "" {
			s.movedFrom[id] = strings.Split(v, "\n")
		}
	}
	s.res = newResolver(entries, s.movedFrom, i.accepts)
	return s
}

// markMissing marks the documents of this source that the walk did not see. Only this source's documents can go
// missing; documents under a path the walk could not read are kept.
func (s *syncState) markMissing(w *walker) {
	seen := make(map[knowledge.DocID]bool, len(w.entries))
	for _, e := range w.entries {
		seen[e.id] = true
	}
	for _, id := range slices.Sorted(maps.Keys(s.catalog)) {
		if seen[id] || !s.ing.owns(s.catalog[id], s.root) || w.covers(s.relOf(id)) {
			continue
		}
		s.addMissing(id)
	}
}

// owns reports whether a catalog document belongs to this source: under
// Scope when set, else with Doc.Path inside root.
func (i *Ingestor) owns(d knowledge.Doc, root string) bool {
	if i.scope != "" {
		return string(d.ID) == i.scope || strings.HasPrefix(string(d.ID), i.scope+"/")
	}
	rel, err := filepath.Rel(root, d.Path)
	return err == nil && filepath.IsLocal(rel)
}

// pendingDoc is this source's incomplete-sync marker: under Scope, or with
// an empty Scope keyed by the root (scopeless sources share the DocID
// space) and with Doc.Path under it, so only this source owns it.
func (i *Ingestor) pendingDoc(root string) knowledge.Doc {
	id := path.Join(i.scope, pendingName)
	if i.scope == "" {
		h := sha256.Sum256([]byte(root))
		id = pendingName + "-" + hex.EncodeToString(h[:6])
	}
	return knowledge.Doc{ID: knowledge.DocID(id), Scope: i.scope, Path: filepath.Join(root, pendingName), Kind: kindPending}
}

// syncState is the state of one Sync. During a run, workers only read
// catalog, movedFrom and res; everything else is owned by the writer (the
// goroutine calling run).
type syncState struct {
	ing        *Ingestor
	rep        *knowledge.Report
	root       string    // absolute source root
	racyFrom   time.Time // files with mtime at or after this are racy
	marker     knowledge.Doc
	pending    bool // the marker is in the store
	marked     bool // this Sync tried to put the marker
	fullRelink bool // an earlier Sync stopped before its relink pass ended
	catalog    map[knowledge.DocID]knowledge.Doc
	movedFrom  map[knowledge.DocID][]string // former paths per doc, read-only during a run
	res        *resolver
	moves      map[knowledge.DocID][]string // former paths of docs moved in this Sync
	written    map[knowledge.DocID]written  // docs committed by PutDoc in this Sync
	outcome    map[knowledge.DocID]outcome
	missing    map[knowledge.DocID]bool // catalog docs not (validly) seen, not yet moved
	byHash     map[[32]byte][]knowledge.DocID
	deferred   []result // new documents whose hash matches a missing document
	arrived    []*entry // documents added or moved in this Sync
}
