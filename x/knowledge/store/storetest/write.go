package storetest

import (
	"crypto/sha256"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
)

func testRoundTrip(t *testing.T, s knowledge.Store) {
	d := mkDoc("relay/docs/auth.md", "md", "relay")
	d.Props = map[string]string{"id": "DEV-061", "tags": "auth,keys", "status": "done"}
	d.Weight = 0.5
	d.Size = 4321
	c0 := mkChunk(d.ID, 0, []string{"Authority model", "8. Teams"}, "", "Team leads restart clients.")
	c1 := mkChunk(d.ID, 1, []string{"Authority model", "9. Keys"}, "keys.ClientPermissions", "ClientPermissions grants rights.")
	put(t, s, d, []knowledge.Chunk{c1, c0}) // out of order on purpose

	got, ok := getDoc(t, s, d.ID)
	if !ok {
		t.Fatalf("GetDoc(%s) not found", d.ID)
	}
	equalDoc(t, got, d)
	equalChunks(t, docChunks(t, s, d.ID), []knowledge.Chunk{c0, c1})
	for _, c := range []knowledge.Chunk{c0, c1} {
		gc, ok := getChunk(t, s, c.ID)
		if !ok {
			t.Fatalf("GetChunk(%s) not found", c.ID)
		}
		equalChunk(t, gc, c)
	}

	// A bare document: nil props, zero time, no chunks.
	bare := knowledge.Doc{ID: "bare.txt", Kind: "text"}
	put(t, s, bare, nil)
	gotBare, ok := getDoc(t, s, bare.ID)
	if !ok {
		t.Fatal("bare doc not found")
	}
	equalDoc(t, gotBare, bare)
	if cs := docChunks(t, s, bare.ID); len(cs) != 0 {
		t.Fatalf("bare doc chunks = %+v, want none", cs)
	}

	// Missing entries.
	if _, ok := getDoc(t, s, "nope.md"); ok {
		t.Fatal("GetDoc(nope.md) found")
	}
	if _, ok := getChunk(t, s, knowledge.NewChunkID("nope.md", 0, "x")); ok {
		t.Fatal("GetChunk(missing) found")
	}
	if cs := docChunks(t, s, "nope.md"); len(cs) != 0 {
		t.Fatalf("DocChunks(nope.md) = %+v", cs)
	}

	// The store owns its copies: caller mutations never leak in or out.
	d.Props["status"] = "mutated"
	c0.Heading[0] = "mutated"
	got.Props["extra"] = "x"
	again, _ := getDoc(t, s, d.ID)
	if again.Props["status"] != "done" || again.Props["extra"] != "" {
		t.Fatalf("props aliased caller maps: %v", again.Props)
	}
	gc, _ := getChunk(t, s, c0.ID)
	if gc.Heading[0] != "Authority model" {
		t.Fatalf("heading aliased caller slice: %q", gc.Heading)
	}
}

func testPutReplaces(t *testing.T, s knowledge.Store) {
	a := mkDoc("r/a.md", "md", "r")
	b := mkDoc("r/b.md", "md", "r")
	put(t, s, b, nil, mkEdge(dn("r/b.md"), dn("r/a.md"), knowledge.LinksTo, 1, "r/b.md"))
	old := mkChunk(a.ID, 0, nil, "", "oldterm appears here")
	put(t, s, a, []knowledge.Chunk{old},
		mkEdge(dn("r/a.md"), dn("r/b.md"), knowledge.LinksTo, 1, "r/a.md"),
		mkEdge(dn("r/a.md"), knowledge.TagNode("old"), knowledge.Tagged, 1, "r/a.md"))

	a2 := a
	a2.Title = "v2"
	a2.Hash = sha256.Sum256([]byte("v2"))
	fresh := mkChunk(a.ID, 0, nil, "", "newterm appears here")
	put(t, s, a2, []knowledge.Chunk{fresh},
		mkEdge(dn("r/a.md"), knowledge.TagNode("new"), knowledge.Tagged, 1, "r/a.md"))

	if hits := search(t, s, []string{"oldterm"}, 10, knowledge.Filter{}); len(hits) != 0 {
		t.Fatalf("old chunk still searchable: %+v", hits)
	}
	if _, ok := getChunk(t, s, old.ID); ok {
		t.Fatal("old chunk still gettable")
	}
	wantDocs(t, search(t, s, []string{"newterm"}, 10, knowledge.Filter{}), a.ID)
	equalChunks(t, docChunks(t, s, a.ID), []knowledge.Chunk{fresh})
	got, _ := getDoc(t, s, a.ID)
	equalDoc(t, got, a2)

	wantEdges(t, neighbors(t, s, []knowledge.NodeID{dn("r/a.md")}, nil, knowledge.Out, 0),
		mkEdge(dn("r/a.md"), knowledge.TagNode("new"), knowledge.Tagged, 1, "r/a.md"))
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{knowledge.TagNode("old")}, nil, knowledge.Both, 0))
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{dn("r/a.md")}, nil, knowledge.In, 0),
		mkEdge(dn("r/b.md"), dn("r/a.md"), knowledge.LinksTo, 1, "r/b.md"))

	// Empty Chunk.Doc, zero Chunk.ID and empty Edge.Source are filled
	// from the document.
	c := knowledge.Chunk{Ord: 0, Text: "implicit owner"}
	put(t, s, mkDoc("r/c.md", "md", "r"), []knowledge.Chunk{c},
		knowledge.Edge{From: dn("r/c.md"), To: knowledge.TagNode("implicit"), Kind: knowledge.Tagged, Weight: 1})
	cs := docChunks(t, s, "r/c.md")
	if len(cs) != 1 || cs[0].Doc != "r/c.md" || cs[0].ID != knowledge.NewChunkID("r/c.md", 0, "implicit owner") {
		t.Fatalf("implicit chunk = %+v", cs)
	}
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{knowledge.TagNode("implicit")}, nil, knowledge.In, 0),
		mkEdge(dn("r/c.md"), knowledge.TagNode("implicit"), knowledge.Tagged, 1, "r/c.md"))
}

func testPutRejectsInvalid(t *testing.T, s knowledge.Store) {
	a := mkDoc("v/a.md", "md", "v")
	ca := mkChunk(a.ID, 0, nil, "", "keepme")
	put(t, s, a, []knowledge.Chunk{ca})
	g := generation(t, s)

	other := mkDoc("v/b.md", "md", "v")
	bad := map[string]knowledge.DocUpdate{
		"empty id": {Doc: knowledge.Doc{Kind: "md"}},
		"edge source mismatch": {Doc: other, Edges: []knowledge.Edge{
			mkEdge(dn("v/b.md"), knowledge.TagNode("x"), knowledge.Tagged, 1, "v/a.md")}},
		"chunk doc mismatch": {Doc: other, Chunks: []knowledge.Chunk{mkChunk("v/a.md", 0, nil, "", "x")}},
		"duplicate chunk id": {Doc: other, Chunks: []knowledge.Chunk{
			mkChunk(other.ID, 0, nil, "", "dup"), mkChunk(other.ID, 0, nil, "", "dup")}},
		"chunk id owned by another doc": {Doc: other, Chunks: []knowledge.Chunk{
			{ID: ca.ID, Doc: other.ID, Text: "steal"}}},
	}
	for name, u := range bad {
		if err := s.PutDoc(t.Context(), u); err == nil {
			t.Errorf("PutDoc(%s) succeeded, want error", name)
		}
	}
	if got := generation(t, s); got != g {
		t.Fatalf("generation moved on failed writes: %d → %d", g, got)
	}
	if _, ok := getDoc(t, s, other.ID); ok {
		t.Fatal("rejected doc was stored")
	}
	equalChunks(t, docChunks(t, s, a.ID), []knowledge.Chunk{ca})
	wantDocs(t, search(t, s, []string{"keepme"}, 10, knowledge.Filter{}), a.ID)
}

func testDelete(t *testing.T, s knowledge.Store) {
	a := mkDoc("d/a.md", "md", "d")
	b := mkDoc("d/b.md", "md", "d")
	ca := mkChunk(a.ID, 0, nil, "", "deleteterm alpha")
	put(t, s, a, []knowledge.Chunk{ca},
		mkEdge(dn("d/a.md"), dn("d/b.md"), knowledge.LinksTo, 1, "d/a.md"),
		mkEdge(dn("d/a.md"), knowledge.TagNode("x"), knowledge.Tagged, 1, "d/a.md"),
		mkEdge(dn("d/a.md"), knowledge.IDNode("DEL-1"), knowledge.Defines, 1, "d/a.md"))
	put(t, s, b, []knowledge.Chunk{mkChunk(b.ID, 0, nil, "", "alpha")},
		mkEdge(dn("d/b.md"), dn("d/a.md"), knowledge.LinksTo, 1, "d/b.md"))

	if err := s.DeleteDoc(t.Context(), a.ID); err != nil {
		t.Fatalf("DeleteDoc: %v", err)
	}
	if _, ok := getDoc(t, s, a.ID); ok {
		t.Fatal("deleted doc still in catalog")
	}
	if cs := docChunks(t, s, a.ID); len(cs) != 0 {
		t.Fatalf("deleted doc chunks = %+v", cs)
	}
	if _, ok := getChunk(t, s, ca.ID); ok {
		t.Fatal("deleted chunk still gettable")
	}
	if hits := search(t, s, []string{"deleteterm"}, 10, knowledge.Filter{}); len(hits) != 0 {
		t.Fatalf("deleted chunk searchable: %+v", hits)
	}
	wantDocs(t, search(t, s, []string{"alpha"}, 10, knowledge.Filter{}), b.ID)
	// Edges b asserts towards a dangle but stay.
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{dn("d/a.md")}, nil, knowledge.Both, 0),
		mkEdge(dn("d/b.md"), dn("d/a.md"), knowledge.LinksTo, 1, "d/b.md"))
	wantEdges(t, neighbors(t, s, []knowledge.NodeID{knowledge.TagNode("x")}, nil, knowledge.Both, 0))
	if n, err := s.Degree(t.Context(), knowledge.TagNode("x")); err != nil || n != 0 {
		t.Fatalf("Degree(tag:x) = %d, %v; want 0", n, err)
	}
	if _, ok, err := s.Resolve(t.Context(), knowledge.IDNode("DEL-1")); err != nil || ok {
		t.Fatalf("Resolve(id:DEL-1) = %v, %v; want false", ok, err)
	}
	if err := s.DeleteDoc(t.Context(), "d/missing.md"); err != nil {
		t.Fatalf("DeleteDoc(missing) = %v, want nil", err)
	}
}
