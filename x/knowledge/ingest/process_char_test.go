package ingest

import (
	"context"
	"crypto/sha256"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

func noErr(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func eq(t *testing.T, what string, got, want any) {
	t.Helper()
	if !reflect.DeepEqual(got, want) {
		t.Errorf("%s = %#v, want %#v", what, got, want)
	}
}

func isTrue(t *testing.T, what string, ok bool) {
	t.Helper()
	if !ok {
		t.Errorf("%s", what)
	}
}

// procEnv writes files under a new root, walks it as a Sync would and returns a sync state over the entries (catalog
// empty, no file racy) and the entry of each file.
func procEnv(t *testing.T, files map[string]string, opts ...Option) (*syncState, map[string]*entry) {
	t.Helper()
	root, err := filepath.Abs(t.TempDir())
	noErr(t, err)
	for rel, content := range files {
		writeFile(t, root, rel, content)
	}
	ing := New(newStore(t), Source{Root: root}, append(testOptions(), opts...)...)
	w := walker{ing: ing, root: root}
	noErr(t, w.walk(context.Background()))
	s := &syncState{
		ing:       ing,
		root:      root,
		racyFrom:  time.Now().Add(time.Hour), // every file is older: none is racy
		catalog:   map[knowledge.DocID]knowledge.Doc{},
		movedFrom: map[knowledge.DocID][]string{},
	}
	s.res = newResolver(w.entries, s.movedFrom, ing.accepts)
	byRel := map[string]*entry{}
	for i := range w.entries {
		byRel[w.entries[i].rel] = &w.entries[i]
	}
	return s, byRel
}

// catalogOf returns the catalog document that a clean earlier Sync would hold for e with content raw.
func catalogOf(e *entry, raw string) knowledge.Doc {
	return knowledge.Doc{ID: e.id, Path: e.abs, Size: e.size, MTime: e.mtime, Hash: sha256.Sum256([]byte(raw)), Props: map[string]string{}}
}

func TestProcessChangedFileIsAnUpdate(t *testing.T) {
	const raw = "# Beta\n\nbeta links [[alpha]] and [[nowhere]]\n"
	s, es := procEnv(t, map[string]string{"notes/beta.md": raw, "notes/alpha.md": "# Alpha\n"})
	e := es["notes/beta.md"]
	s.movedFrom[e.id] = []string{"old/beta.md", "older/beta.md"}

	r := s.process(context.Background(), job{e: e})
	noErr(t, r.err)
	eq(t, "kind", r.kind, resUpdate)
	eq(t, "restamp", r.restamp, false)
	d := r.doc
	eq(t, "ID", d.ID, e.id)
	eq(t, "Scope", d.Scope, "notes")
	eq(t, "Path", d.Path, e.abs)
	eq(t, "Kind", d.Kind, "md")
	eq(t, "Size", d.Size, int64(len(raw)))
	isTrue(t, "MTime is the file's", d.MTime.Equal(e.mtime))
	eq(t, "Hash", d.Hash, sha256.Sum256([]byte(raw)))
	eq(t, "Title", d.Title, "Beta")
	eq(t, "Weight", d.Weight, float32(1))
	eq(t, "Props", d.Props, map[string]string{PropMissing: "1", PropMovedFrom: "old/beta.md\nolder/beta.md"})
	isTrue(t, "chunks", len(r.chunks) > 0)
	// the link to alpha, and the unresolved one as an edge to a "missing:" node
	eq(t, "edges", r.edges, []knowledge.Edge{
		{From: dn("notes/beta.md"), To: dn("notes/alpha.md"), Kind: knowledge.LinksTo, Weight: 1, Source: "notes/beta.md"},
		{From: dn("notes/beta.md"), To: "missing:nowhere", Kind: knowledge.LinksTo, Weight: 1, Source: "notes/beta.md"},
	})
	eq(t, "secrets", r.secrets, 0)
}

func TestProcessLeavesAnUnchangedFileAlone(t *testing.T) {
	const raw = "# Alpha\n\nbody\n"
	s, es := procEnv(t, map[string]string{"a.md": raw})
	e := es["a.md"]
	s.catalog[e.id] = catalogOf(e, raw)

	r := s.process(context.Background(), job{e: e})
	eq(t, "kind", r.kind, resUnchanged)
	eq(t, "doc (nothing was read)", r.doc, knowledge.Doc{})

	// force re-chunks it whatever the catalog says
	r = s.process(context.Background(), job{e: e, force: true})
	eq(t, "forced kind", r.kind, resUpdate)
	eq(t, "forced title", r.doc.Title, "Alpha")
}

func TestProcessSameContentNewMTimeIsATouch(t *testing.T) {
	const raw = "# Alpha\n\nbody\n"
	s, es := procEnv(t, map[string]string{"a.md": raw})
	e := es["a.md"]
	cat := catalogOf(e, raw)
	cat.MTime = e.mtime.Add(-time.Minute)
	s.catalog[e.id] = cat

	r := s.process(context.Background(), job{e: e})
	eq(t, "kind", r.kind, resTouch)
	eq(t, "ID", r.doc.ID, e.id)
	eq(t, "Hash", r.doc.Hash, cat.Hash)
	eq(t, "chunks", len(r.chunks), 0)
}

// A file as new as the racy line is stored with the racy marker; a catalog document that had no marker but whose
// content is the same is restamped, not re-indexed from scratch.
func TestProcessRacyFileIsRestampedWhenOnlyTheMarkerChanges(t *testing.T) {
	const raw = "# Alpha\n\nbody\n"
	s, es := procEnv(t, map[string]string{"a.md": raw})
	e := es["a.md"]
	s.racyFrom = e.mtime // the file is at the racy line
	cat := catalogOf(e, raw)
	cat.Size++ // so the stat shortcut does not apply; the hash is the same
	s.catalog[e.id] = cat

	r := s.process(context.Background(), job{e: e})
	eq(t, "kind", r.kind, resUpdate)
	eq(t, "restamp", r.restamp, true)
	eq(t, "racy prop", r.doc.Props[propRacy], "1")
}

func TestProcessSkipsAndErrors(t *testing.T) {
	s, es := procEnv(t, map[string]string{
		"big.md":    "# Big\n\n" + strings.Repeat("x", 200) + "\n",
		"bin.md":    "# Bin\n\x00\x01\x02 binary",
		"gone.md":   "# Gone\n",
		"broken.md": "# Broken\n",
	})
	s.ing.maxSize = 100 // after the walk, which would not list the big file
	noErr(t, os.Remove(es["gone.md"].abs))

	eq(t, "over the size cap", s.process(context.Background(), job{e: es["big.md"]}).kind, resSkip)
	eq(t, "a NUL byte in the first bytes", s.process(context.Background(), job{e: es["bin.md"]}).kind, resSkip)

	r := s.process(context.Background(), job{e: es["gone.md"]})
	eq(t, "missing file kind", r.kind, resErr)
	if r.err == nil || !strings.HasPrefix(r.err.Error(), "ingest: read gone.md: ") || !errors.Is(r.err, os.ErrNotExist) {
		t.Errorf("missing file error = %v", r.err)
	}

	es["broken.md"].chunker = failingChunker{}
	r = s.process(context.Background(), job{e: es["broken.md"]})
	eq(t, "chunk failure kind", r.kind, resErr)
	if r.err == nil || r.err.Error() != "ingest: chunk broken.md: boom" {
		t.Errorf("chunk failure error = %v", r.err)
	}
}

type failingChunker struct{}

func (failingChunker) Accepts(string) bool { return true }
func (failingChunker) Chunk(knowledge.Doc, []byte) (knowledge.ChunkResult, error) {
	return knowledge.ChunkResult{}, errors.New("boom")
}

func TestProcessCancelledReturnsTheJobAlone(t *testing.T) {
	s, es := procEnv(t, map[string]string{"a.md": "# A\n"})
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	r := s.process(ctx, job{e: es["a.md"]})
	eq(t, "kind", r.kind, resCancelled)
	isTrue(t, "job kept", r.job.e == es["a.md"])
	eq(t, "err", r.err, error(nil))
}

// A catalog document with this DocID that belongs to another source, and whose file still exists, is not overwritten.
func TestProcessRefusesAnotherSourcesDocID(t *testing.T) {
	s, es := procEnv(t, map[string]string{"a.md": "# A\n"})
	e := es["a.md"]
	other := filepath.Join(t.TempDir(), "elsewhere.md")
	noErr(t, os.WriteFile(other, []byte("x"), 0o644))
	s.catalog[e.id] = knowledge.Doc{ID: e.id, Path: other}

	r := s.process(context.Background(), job{e: e})
	eq(t, "kind", r.kind, resErr)
	if want := "ingest: a.md: DocID collides with " + other + " of another source; skipped"; r.err == nil || r.err.Error() != want {
		t.Errorf("error = %v, want %q", r.err, want)
	}

	// the other file is gone: the catalog entry is stale and the id is ours
	noErr(t, os.Remove(other))
	eq(t, "kind after the other file is gone", s.process(context.Background(), job{e: e}).kind, resUpdate)
}

// Secret lines are redacted before chunking and counted.
func TestProcessCountsDroppedSecrets(t *testing.T) {
	seed := "SUA" + strings.Repeat("ABCDEFGH234567", 4)
	s, es := procEnv(t, map[string]string{"s.md": "# S\n\nmarker\n\nseed " + seed + "\n"})
	r := s.process(context.Background(), job{e: es["s.md"]})
	eq(t, "kind", r.kind, resUpdate)
	eq(t, "secrets", r.secrets, 1)
}

type propsChunker struct{ props map[string]string }

func (propsChunker) Accepts(string) bool { return true }
func (c propsChunker) Chunk(knowledge.Doc, []byte) (knowledge.ChunkResult, error) {
	return knowledge.ChunkResult{Title: "T", Props: c.props}, nil
}

// The counters, former paths and marker are this package's: whatever a chunker puts under their names is dropped, and
// its other properties stay.
func TestProcessDropsReservedPropertiesFromTheChunker(t *testing.T) {
	s, es := procEnv(t, map[string]string{"a.md": "# A\n"})
	e := es["a.md"]
	e.chunker = propsChunker{props: map[string]string{
		PropMissing: "5", PropFuzzy: "6", propStale: "1", PropMovedFrom: "x", propRacy: "1", "package": "keys",
	}}
	r := s.process(context.Background(), job{e: e})
	eq(t, "kind", r.kind, resUpdate)
	eq(t, "Props", r.doc.Props, map[string]string{"package": "keys"})
}
