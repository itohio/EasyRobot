// Conformance tests for MoveDoc and TouchDoc.

package storetest

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

const moveOldID, moveNewID = "old/dir/a.md", "new/dir/a.md"

// moveFixture is the document testMove moves (its chunks and its target document).
type moveFixture struct {
	chunks [2]knowledge.Chunk
	to     knowledge.Doc
}

// putMoveFixture stores moveOldID with two chunks and edges (a tag, a link out, a self link, a link in from another
// document) and returns what to move it to.
func putMoveFixture(t *testing.T, s knowledge.Store) moveFixture {
	t.Helper()
	const oldID = moveOldID
	a := mkDoc(oldID, "md", "old")
	c0 := mkChunk(a.ID, 0, nil, "", "moveterm alpha")
	c1 := mkChunk(a.ID, 1, []string{"Sec"}, "", "beta")
	put(t, s, a, []knowledge.Chunk{c0, c1},
		mkEdge(dn(oldID), knowledge.TagNode("t"), knowledge.Tagged, 1, oldID),
		mkEdge(dn(oldID), dn("other/c.md"), knowledge.LinksTo, 1, oldID),
		mkEdge(dn(oldID), dn(oldID), knowledge.LinksTo, 0.5, oldID))
	put(t, s, mkDoc("other/b.md", "md", "other"), nil,
		mkEdge(dn("other/b.md"), dn(oldID), knowledge.LinksTo, 1, "other/b.md"))
	put(t, s, mkDoc("other/c.md", "md", "other"), nil)

	to := mkDoc(moveNewID, "md", "new")
	to.Title = "moved"
	to.Hash = a.Hash
	return moveFixture{chunks: [2]knowledge.Chunk{c0, c1}, to: to}
}

// rekeyed returns the fixture's chunks as they are after the move: under the new document and with re-keyed ids.
func (m moveFixture) rekeyed() []knowledge.Chunk {
	var want []knowledge.Chunk
	for _, c := range m.chunks {
		c.Doc = moveNewID
		c.ID = knowledge.NewChunkID(moveNewID, c.Ord, c.Text)
		want = append(want, c)
	}
	return want
}

func testMove(t *testing.T, s knowledge.Store) {
	m := putMoveFixture(t, s)
	if err := s.MoveDoc(t.Context(), moveOldID, m.to); err != nil {
		t.Fatalf("MoveDoc: %v", err)
	}
	checkMovedCatalogAndChunks(t, s, m)
	checkMovedSearch(t, s, m)
	checkMovedEdges(t, s)
	checkMoveSameIDAndErrors(t, s, m)
}

// checkMovedCatalogAndChunks checks the catalog entries and the chunks, under the old and the new id.
func checkMovedCatalogAndChunks(t *testing.T, s knowledge.Store, m moveFixture) {
	t.Helper()
	const oldID, newID = moveOldID, moveNewID
	if _, ok := getDoc(t, s, oldID); ok {
		t.Fatal("old id still in catalog")
	}
	got, ok := getDoc(t, s, newID)
	if !ok {
		t.Fatal("new id not in catalog")
	}
	equalDoc(t, got, m.to)

	want := m.rekeyed()
	equalChunks(t, docChunks(t, s, newID), want)
	if cs := docChunks(t, s, oldID); len(cs) != 0 {
		t.Fatalf("old id still has chunks: %+v", cs)
	}
	if _, ok := getChunk(t, s, m.chunks[0].ID); ok {
		t.Fatal("chunk still gettable under its old id")
	}
	if gc, ok := getChunk(t, s, want[0].ID); !ok || gc.Doc != newID {
		t.Fatalf("GetChunk(new id) = %+v, %v", gc, ok)
	}
}

// checkMovedSearch checks that the moved chunks are searchable under the new id and path, and not the old.
func checkMovedSearch(t *testing.T, s knowledge.Store, m moveFixture) {
	t.Helper()
	const newID = moveNewID
	want := m.rekeyed()
	hits := search(t, s, []string{"moveterm"}, 10, knowledge.Filter{})
	wantDocs(t, hits, newID)
	if hits[0].Chunk != want[0].ID {
		t.Fatalf("hit chunk = %s, want %s", hits[0].Chunk, want[0].ID)
	}
	if hits := search(t, s, []string{"new"}, 10, knowledge.Filter{}); len(hits) != 2 || hits[0].Doc != newID {
		t.Fatalf("path field not re-keyed: %+v", hits)
	}
	if hits := search(t, s, []string{"old"}, 10, knowledge.Filter{}); len(hits) != 0 {
		t.Fatalf("old path still indexed: %+v", hits)
	}
	wantDocs(t, search(t, s, []string{"moveterm"}, 10, knowledge.Filter{In: []string{"new"}}), newID)
}

// checkMovedEdges checks that the edges the document asserted and the edges ending at it follow it to the new id.
func checkMovedEdges(t *testing.T, s knowledge.Store) {
	t.Helper()
	const oldID, newID = moveOldID, moveNewID
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{dn(newID)}, nil, knowledge.Out, 0),
		mkEdge(dn(newID), dn("other/c.md"), knowledge.LinksTo, 1, newID),
		mkEdge(dn(newID), knowledge.TagNode("t"), knowledge.Tagged, 1, newID),
		mkEdge(dn(newID), dn(newID), knowledge.LinksTo, 0.5, newID))
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{dn(newID)}, nil, knowledge.In, 0),
		mkEdge(dn("other/b.md"), dn(newID), knowledge.LinksTo, 1, "other/b.md"),
		mkEdge(dn(newID), dn(newID), knowledge.LinksTo, 0.5, newID))
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{dn(oldID)}, nil, knowledge.Both, 0))
}

// checkMoveSameIDAndErrors checks a move onto the same id (the catalog entry only changes), a missing source and an
// empty target id.
func checkMoveSameIDAndErrors(t *testing.T, s knowledge.Store, m moveFixture) {
	t.Helper()
	const newID = moveNewID
	to := m.to
	to.Path = "/elsewhere/a.md"
	if err := s.MoveDoc(t.Context(), newID, to); err != nil {
		t.Fatalf("MoveDoc(same id): %v", err)
	}
	got, _ := getDoc(t, s, newID)
	equalDoc(t, got, to)
	equalChunks(t, docChunks(t, s, newID), m.rekeyed())

	if err := s.MoveDoc(t.Context(), "missing.md", mkDoc("x.md", "md", "")); err == nil {
		t.Fatal("MoveDoc(missing) succeeded")
	}
	if err := s.MoveDoc(t.Context(), newID, knowledge.Doc{}); err == nil {
		t.Fatal("MoveDoc to empty id succeeded")
	}
}

func testMoveOntoExisting(t *testing.T, s knowledge.Store) {
	a := mkDoc("m/a.md", "md", "m")
	put(t, s, a, []knowledge.Chunk{mkChunk(a.ID, 0, nil, "", "sourceterm")})
	target := mkDoc("m/t.md", "md", "m")
	put(t, s, target, []knowledge.Chunk{mkChunk(target.ID, 0, nil, "", "targetterm")},
		mkEdge(dn("m/t.md"), knowledge.TagNode("z"), knowledge.Tagged, 1, "m/t.md"))

	if err := s.MoveDoc(t.Context(), a.ID, target); err != nil {
		t.Fatalf("MoveDoc onto existing: %v", err)
	}
	if hits := search(t, s, []string{"targetterm"}, 10, knowledge.Filter{}); len(hits) != 0 {
		t.Fatalf("replaced target still searchable: %+v", hits)
	}
	wantDocs(t, search(t, s, []string{"sourceterm"}, 10, knowledge.Filter{}), target.ID)
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{knowledge.TagNode("z")}, nil, knowledge.Both, 0))
	if _, ok := getDoc(t, s, a.ID); ok {
		t.Fatal("source id still in catalog")
	}
}

func testTouch(t *testing.T, s knowledge.Store) {
	d := mkDoc("t/a.md", "md", "t")
	d.Props = map[string]string{"status": "todo"}
	c := mkChunk(d.ID, 0, []string{"H"}, "", "touchterm")
	put(t, s, d, []knowledge.Chunk{c})
	t2 := baseTime.Add(time.Hour + 5*time.Second)
	if err := s.TouchDoc(t.Context(), d.ID, t2); err != nil {
		t.Fatalf("TouchDoc: %v", err)
	}
	want := d
	want.MTime = t2
	got, _ := getDoc(t, s, d.ID)
	equalDoc(t, got, want)
	equalChunks(t, docChunks(t, s, d.ID), []knowledge.Chunk{c})
	wantDocs(t, search(t, s, []string{"touchterm"}, 10, knowledge.Filter{}), d.ID)
	if err := s.TouchDoc(t.Context(), "t/missing.md", t2); err == nil {
		t.Fatal("TouchDoc(missing) succeeded")
	}
}
