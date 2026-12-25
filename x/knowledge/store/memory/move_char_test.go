package memory_test

import (
	"crypto/sha256"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

func moveDoc(id string) knowledge.Doc {
	return knowledge.Doc{
		ID: knowledge.DocID(id), Scope: "m", Path: "/m/" + id, Kind: "md", Title: id,
		Size: 10, MTime: time.Unix(1700000000, 0), Hash: sha256.Sum256([]byte(id)), Weight: 1,
	}
}

func moveChunk(doc knowledge.DocID, text string) knowledge.Chunk {
	return knowledge.Chunk{
		ID: knowledge.NewChunkID(doc, 0, text), Doc: doc, Ord: 0, Lines: [2]int{1, 2},
		Text: text, Hash: sha256.Sum256([]byte(text)), Tokens: 1,
	}
}

// Moving a document onto an existing one replaces it, even when a re-keyed
// chunk gets the very id of one of the replaced document's chunks.
func TestMoveDocOntoADocWithTheSameChunkID(t *testing.T) {
	s := open(t)
	ctx := t.Context()
	a, b := moveDoc("m/a.md"), moveDoc("m/b.md")
	for _, d := range []knowledge.Doc{a, b} {
		if err := s.PutDoc(ctx, knowledge.DocUpdate{Doc: d, Chunks: []knowledge.Chunk{moveChunk(d.ID, "same words")}}); err != nil {
			t.Fatal(err)
		}
	}
	if err := s.MoveDoc(ctx, a.ID, b); err != nil {
		t.Fatalf("MoveDoc onto a doc with an identical chunk: %v", err)
	}
	cs, err := s.DocChunks(ctx, b.ID)
	if err != nil || len(cs) != 1 || cs[0].Doc != b.ID || cs[0].ID != knowledge.NewChunkID(b.ID, 0, "same words") {
		t.Fatalf("chunks of the target = %+v, %v", cs, err)
	}
	if _, ok, _ := s.GetDoc(ctx, a.ID); ok {
		t.Error("source still in the catalog")
	}
}
