package ingest

import (
	"context"
	"errors"
	"iter"
	"os"
	"path"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// failList is a store whose catalog listing fails after yielding the documents already in it.
type failList struct {
	knowledge.Store
	err error
}

func (f failList) ListDocs(ctx context.Context) iter.Seq2[knowledge.Doc, error] {
	return func(yield func(knowledge.Doc, error) bool) { yield(knowledge.Doc{}, f.err) }
}

// TestSyncEarlyExits pins the errors Sync returns before it walks: a cancelled context, an empty root, a failing
// catalog listing, an unreadable root. Each returns a report with a positive Duration and no counted work.
func TestSyncEarlyExits(t *testing.T) {
	boom := errors.New("boom")
	cancelled, cancel := context.WithCancel(context.Background())
	cancel()
	missing := filepath.Join(t.TempDir(), "nope")
	for _, c := range []struct {
		name string
		ing  *Ingestor
		ctx  context.Context
		want string
		is   error
	}{
		{"cancelled", New(newStore(t), Source{Root: t.TempDir()}, testOptions()...), cancelled, "context canceled", context.Canceled},
		{"empty root", New(newStore(t), Source{}, testOptions()...), context.Background(), "ingest: empty source root", nil},
		{"catalog fails", New(failList{newStore(t), boom}, Source{Root: t.TempDir()}, testOptions()...), context.Background(), "ingest: list catalog: boom", boom},
		{"root missing", New(newStore(t), Source{Root: missing}, testOptions()...), context.Background(), "", nil},
	} {
		rep, err := c.ing.Sync(c.ctx)
		if err == nil {
			t.Errorf("%s: no error", c.name)
			continue
		}
		if c.want != "" && err.Error() != c.want {
			t.Errorf("%s: error %q, want %q", c.name, err, c.want)
		}
		if c.is != nil && !errors.Is(err, c.is) {
			t.Errorf("%s: error %v is not %v", c.name, err, c.is)
		}
		if c.name == "root missing" && !strings.HasPrefix(err.Error(), "ingest: read root: open "+missing) {
			t.Errorf("root missing: error %q", err)
		}
		if rep.Duration <= 0 || countsOf(rep) != (counts{}) {
			t.Errorf("%s: report %+v, want a Duration and no counts", c.name, rep)
		}
	}
}

func putForeign(t *testing.T, st knowledge.Store, id, path, scope string) {
	t.Helper()
	d := knowledge.Doc{ID: knowledge.DocID(id), Scope: scope, Path: path, Kind: "md", Title: id}
	if err := st.PutDoc(context.Background(), knowledge.DocUpdate{Doc: d}); err != nil {
		t.Fatal(err)
	}
}

// Only the documents of the source go missing: with no scope, the ones whose path is inside the root; with a scope, the
// ones under it. Other documents of the same store are left alone.
func TestSyncDeletesOnlyOwnDocuments(t *testing.T) {
	for _, scope := range []string{"", "ws"} {
		root, err := filepath.EvalSymlinks(t.TempDir())
		if err != nil {
			t.Fatal(err)
		}
		writeFile(t, root, "a.md", "# A\n")
		writeFile(t, root, "b.md", "# B\n")
		st := newStore(t)
		ing := New(st, Source{Root: root, Scope: scope}, testOptions()...)
		wantCounts(t, sync1(t, ing), counts{Added: 2})
		p := func(id string) string { return path.Join(scope, id) }
		// a document of another source: path outside the root, id outside the scope
		putForeign(t, st, "elsewhere/x.md", filepath.Join(t.TempDir(), "x.md"), "other")
		if scope == "" {
			// no scope: ownership is by path, so a stray document whose path is inside the root is the source's
			putForeign(t, st, "stray.md", filepath.Join(root, "stray.md"), "")
		}
		if err := os.Remove(filepath.Join(root, "b.md")); err != nil {
			t.Fatal(err)
		}
		rep := sync1(t, ing)
		wantDeleted := 1
		if scope == "" {
			wantDeleted = 2 // b.md and the stray
		}
		if rep.Deleted != wantDeleted || rep.Added != 0 {
			t.Errorf("scope %q: report %+v, want %d deleted", scope, countsOf(rep), wantDeleted)
		}
		got := docIDs(t, st)
		want := ids(p("a.md"), "elsewhere/x.md")
		slices.Sort(want)
		if !slices.Equal(got, want) {
			t.Errorf("scope %q: documents %v, want %v", scope, got, want)
		}
	}
}

// A directory the walk cannot read keeps its documents: they are not deleted, and the failure is in Report.Errors.
func TestSyncKeepsDocumentsUnderAnUnreadableDirectory(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("root can read any directory")
	}
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, root, "a.md", "# A\n")
	writeFile(t, root, "sub/b.md", "# B\n")
	st := newStore(t)
	ing := New(st, Source{Root: root}, testOptions()...)
	wantCounts(t, sync1(t, ing), counts{Added: 2})
	if err := os.Chmod(filepath.Join(root, "sub"), 0); err != nil {
		t.Fatal(err)
	}
	defer os.Chmod(filepath.Join(root, "sub"), 0o755)
	rep, err := ing.Sync(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if countsOf(rep).Deleted != 0 {
		t.Errorf("report %+v: a document under the unreadable directory was deleted", countsOf(rep))
	}
	if got := docIDs(t, st); !slices.Equal(got, ids("a.md", "sub/b.md")) {
		t.Errorf("documents %v, want both kept", got)
	}
	if len(rep.Errors) != 1 || !strings.Contains(rep.Errors[0].Error(), "sub") {
		t.Errorf("errors %v, want one naming sub", rep.Errors)
	}
}

// The marker of an interrupted Sync is not a document of the source: it is not counted or deleted as one, and it is
// gone after a Sync that ends without errors.
func TestSyncClearsALeftoverMarker(t *testing.T) {
	root, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	writeFile(t, root, "a.md", "# A\n")
	st := newStore(t)
	ing := New(st, Source{Root: root}, testOptions()...)
	marker := ing.pendingDoc(root)
	if err := st.PutDoc(context.Background(), knowledge.DocUpdate{Doc: marker}); err != nil {
		t.Fatal(err)
	}
	wantCounts(t, sync1(t, ing), counts{Added: 1})
	if got := docIDs(t, st); !slices.Equal(got, ids("a.md")) {
		t.Errorf("documents %v, want only a.md (marker %s cleared)", got, marker.ID)
	}
	if d, ok := getDoc(t, st, marker.ID); ok {
		t.Errorf("marker still there: %+v", d)
	}
}
