// Conformance tests for generation, reopening and listing.

package storetest

import (
	"fmt"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

func testGeneration(t *testing.T, s knowledge.Store) {
	g := generation(t, s)
	step := func(what string, err error) {
		t.Helper()
		if err != nil {
			t.Fatalf("%s: %v", what, err)
		}
		n := generation(t, s)
		if n <= g {
			t.Fatalf("generation after %s = %d, want > %d", what, n, g)
		}
		g = n
	}
	ctx := t.Context()
	a, b := mkDoc("g/a.md", "md", "g"), mkDoc("g/b.md", "md", "g")
	step("put a", s.PutDoc(ctx, knowledge.DocUpdate{Doc: a, Chunks: []knowledge.Chunk{mkChunk(a.ID, 0, nil, "", "x")}}))
	step("put b", s.PutDoc(ctx, knowledge.DocUpdate{Doc: b, Edges: []knowledge.Edge{
		mkEdge(dn("g/b.md"), dn("g/a.md"), knowledge.LinksTo, 1, "g/b.md")}}))
	step("touch a", s.TouchDoc(ctx, a.ID, baseTime.Add(time.Minute)))
	step("move a", s.MoveDoc(ctx, a.ID, mkDoc("g/a2.md", "md", "g")))
	step("delete b", s.DeleteDoc(ctx, b.ID))

	if err := s.TouchDoc(ctx, "g/missing.md", baseTime); err == nil {
		t.Fatal("TouchDoc(missing) succeeded")
	}
	if err := s.MoveDoc(ctx, "g/missing.md", mkDoc("g/z.md", "md", "g")); err == nil {
		t.Fatal("MoveDoc(missing) succeeded")
	}
	if err := s.PutDoc(ctx, knowledge.DocUpdate{}); err == nil {
		t.Fatal("PutDoc(empty) succeeded")
	}
	if n := generation(t, s); n != g {
		t.Fatalf("generation after failed writes = %d, want %d", n, g)
	}
}

func testReopen(t *testing.T, s knowledge.Store, reopen func(*testing.T, knowledge.Store) knowledge.Store) {
	a := mkDoc("p/a.md", "md", "p")
	a.Props = map[string]string{"id": "RE-1"}
	ca := mkChunk(a.ID, 0, []string{"Persist", "Me"}, "p.Sym", "persistterm survives restart")
	put(t, s, a, []knowledge.Chunk{ca},
		mkEdge(dn("p/a.md"), knowledge.IDNode("RE-1"), knowledge.Defines, 1, "p/a.md"))
	put(t, s, mkDoc("p/b.md", "md", "p"), nil,
		mkEdge(dn("p/b.md"), dn("p/a.md"), knowledge.LinksTo, 1, "p/b.md"))
	if err := s.TouchDoc(t.Context(), "p/b.md", baseTime.Add(time.Second)); err != nil {
		t.Fatal(err)
	}
	g := generation(t, s)

	s = reopen(t, s)
	got, ok := getDoc(t, s, a.ID)
	if !ok {
		t.Fatal("doc lost on reopen")
	}
	equalDoc(t, got, a)
	equalChunks(t, docChunks(t, s, a.ID), []knowledge.Chunk{ca})
	wantDocs(t, search(t, s, []string{"persistterm"}, 10, knowledge.Filter{}), a.ID)
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{dn("p/a.md")}, nil, knowledge.In, 0),
		mkEdge(dn("p/b.md"), dn("p/a.md"), knowledge.LinksTo, 1, "p/b.md"))
	if d, ok, err := s.Resolve(t.Context(), knowledge.IDNode("re-1")); err != nil || !ok || d != a.ID {
		t.Fatalf("Resolve after reopen = %q, %v, %v", d, ok, err)
	}
	if n := generation(t, s); n != g {
		t.Fatalf("generation after reopen = %d, want %d", n, g)
	}
	put(t, s, mkDoc("p/c.md", "md", "p"), nil)
	if n := generation(t, s); n <= g {
		t.Fatalf("generation after reopen+put = %d, want > %d", n, g)
	}
}

func testListDocs(t *testing.T, s knowledge.Store) {
	for _, err := range s.ListDocs(t.Context()) {
		if err != nil {
			t.Fatalf("ListDocs(empty): %v", err)
		}
		t.Fatal("ListDocs on an empty store yielded a doc")
	}
	want := map[knowledge.DocID]knowledge.Doc{}
	for _, id := range []string{"l/c.md", "l/a.md", "l/b/z.go", "l/b.md"} {
		d := mkDoc(id, "md", "l")
		want[d.ID] = d
		put(t, s, d, nil)
	}
	var ids []knowledge.DocID
	for d, err := range s.ListDocs(t.Context()) {
		if err != nil {
			t.Fatalf("ListDocs: %v", err)
		}
		equalDoc(t, d, want[d.ID])
		ids = append(ids, d.ID)
	}
	wantIDs := []knowledge.DocID{"l/a.md", "l/b.md", "l/b/z.go", "l/c.md"}
	if fmt.Sprint(ids) != fmt.Sprint(wantIDs) {
		t.Fatalf("ListDocs order = %q, want %q", ids, wantIDs)
	}
	n := 0
	for range s.ListDocs(t.Context()) {
		n++
		break
	}
	if n != 1 {
		t.Fatalf("early break yielded %d", n)
	}
}
