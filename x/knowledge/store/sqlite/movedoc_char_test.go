package sqlite

import (
	"context"
	"crypto/sha256"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/token"
)

func charDoc(id, scope string) knowledge.Doc {
	return knowledge.Doc{ID: knowledge.DocID(id), Scope: scope, Path: "/ws/" + id, Kind: "md", Title: "t " + id, Size: 10,
		MTime: time.Unix(1700000000, 5), Hash: sha256.Sum256([]byte(id)), Weight: 1}
}

func charChunk(doc string, ord int, heading []string, symbol, text string) knowledge.Chunk {
	return knowledge.Chunk{ID: knowledge.NewChunkID(knowledge.DocID(doc), ord, text), Doc: knowledge.DocID(doc), Ord: ord, Heading: heading,
		Symbol: symbol, Lines: [2]int{ord + 1, ord + 2}, Text: text, Hash: sha256.Sum256([]byte(text)), Tokens: token.Count(text)}
}

func charPut(t *testing.T, s *Store, d knowledge.Doc, chunks []knowledge.Chunk, edges ...knowledge.Edge) {
	t.Helper()
	if err := s.PutDoc(context.Background(), knowledge.DocUpdate{Doc: d, Chunks: chunks, Edges: edges}); err != nil {
		t.Fatal(err)
	}
}

func charEdge(from, to string, kind knowledge.EdgeKind, w float32, src string) knowledge.Edge {
	return knowledge.Edge{From: knowledge.NodeID(from), To: knowledge.NodeID(to), Kind: kind, Weight: w, Source: knowledge.DocID(src)}
}

// rawRows renders one query's rows as "a|b|c" lines.
func rawRows(t *testing.T, s *Store, q string, args ...any) string {
	t.Helper()
	rows, err := s.db.Query(q, args...)
	if err != nil {
		t.Fatal(err)
	}
	defer rows.Close()
	cols, _ := rows.Columns()
	var out []string
	for rows.Next() {
		vals := make([]any, len(cols))
		ptrs := make([]any, len(cols))
		for i := range vals {
			ptrs[i] = &vals[i]
		}
		if err := rows.Scan(ptrs...); err != nil {
			t.Fatal(err)
		}
		parts := make([]string, len(cols))
		for i, v := range vals {
			if b, ok := v.([]byte); ok {
				parts[i] = fmt.Sprintf("%x", b)
				if len(parts[i]) > 8 {
					parts[i] = parts[i][:8]
				}
			} else {
				parts[i] = fmt.Sprint(v)
			}
		}
		out = append(out, strings.Join(parts, "|"))
	}
	return strings.Join(out, "\n")
}

func TestMoveDocTables(t *testing.T) {
	s := openAt(t, ":memory:")
	a := charDoc("old/a.md", "old")
	c0 := charChunk("old/a.md", 0, []string{"H", "Sub"}, "pkg.F", "moveterm alpha")
	c1 := charChunk("old/a.md", 1, nil, "", "beta gamma")
	charPut(t, s, a, []knowledge.Chunk{c0, c1},
		charEdge("doc:old/a.md", "tag:t", knowledge.Tagged, 1, "old/a.md"),
		charEdge("doc:old/a.md", "doc:x.md", knowledge.LinksTo, 0.25, "old/a.md"),
		charEdge("doc:old/a.md", "doc:old/a.md", knowledge.LinksTo, 0.5, "old/a.md"))
	// x.md asserts edges to both the old and the new name: they merge after the move, keeping the higher weight
	charPut(t, s, charDoc("x.md", "x"), nil,
		charEdge("doc:x.md", "doc:old/a.md", knowledge.LinksTo, 2, "x.md"),
		charEdge("doc:x.md", "doc:new/a.md", knowledge.LinksTo, 3, "x.md"))
	// a document already at the target id is replaced: its own edges go with it
	charPut(t, s, charDoc("new/a.md", "new"), nil, charEdge("doc:new/a.md", "doc:x.md", knowledge.LinksTo, 0.75, "new/a.md"))

	to := charDoc("new/a.md", "new")
	to.Title = "moved"
	if err := s.MoveDoc(context.Background(), a.ID, to); err != nil {
		t.Fatal(err)
	}

	if got, want := rawRows(t, s, `SELECT id, scope, path, title FROM docs ORDER BY id`),
		"new/a.md|new|/ws/new/a.md|moved\nx.md|x|/ws/x.md|t x.md"; got != want {
		t.Errorf("docs:\n%s\nwant\n%s", got, want)
	}
	newID := func(ord int, text string) string {
		id := knowledge.NewChunkID("new/a.md", ord, text)
		return fmt.Sprintf("%x", id[:])[:8]
	}
	if got, want := rawRows(t, s, `SELECT id, doc, ord, heading, symbol, text FROM chunks ORDER BY ord`),
		newID(0, c0.Text)+`|new/a.md|0|["H","Sub"]|pkg.F|moveterm alpha`+"\n"+newID(1, c1.Text)+`|new/a.md|1|null||beta gamma`; got != want {
		t.Errorf("chunks:\n%s\nwant\n%s", got, want)
	}
	// every chunk row has exactly one FTS row under its rid, and the path field follows the new path
	if got := rawRows(t, s, `SELECT count(*) FROM chunks_fts`); got != "2" {
		t.Errorf("fts rows = %s, want 2", got)
	}
	if got := rawRows(t, s, `SELECT c.ord FROM chunks_fts f JOIN chunks c ON c.rid = f.rowid WHERE chunks_fts MATCH 'moveterm'`); got != "0" {
		t.Errorf("fts match moveterm -> ords %q", got)
	}
	if got := rawRows(t, s, `SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'path:old'`); got != "0" {
		t.Errorf("old path still indexed: %s", got)
	}
	if got := rawRows(t, s, `SELECT count(*) FROM chunks_fts WHERE chunks_fts MATCH 'path:new'`); got != "2" {
		t.Errorf("new path indexed for %s chunks, want 2", got)
	}
	if got, want := rawRows(t, s, `SELECT src, dst, kind, weight, source FROM edges ORDER BY src, dst, kind, source`),
		fmt.Sprintf("doc:new/a.md|doc:new/a.md|%d|0.5|new/a.md\n", knowledge.LinksTo)+
			fmt.Sprintf("doc:new/a.md|doc:x.md|%d|0.25|new/a.md\n", knowledge.LinksTo)+
			fmt.Sprintf("doc:new/a.md|tag:t|%d|1|new/a.md\n", knowledge.Tagged)+
			fmt.Sprintf("doc:x.md|doc:new/a.md|%d|3|x.md", knowledge.LinksTo); got != want {
		t.Errorf("edges:\n%s\nwant\n%s", got, want)
	}
}

func TestMoveDocErrorsLeaveStateUntouched(t *testing.T) {
	snapshot := func(s *Store) string {
		return rawRows(t, s, `SELECT id FROM docs ORDER BY id`) + "#" + rawRows(t, s, `SELECT id, doc, ord FROM chunks ORDER BY rid`) +
			"#" + rawRows(t, s, `SELECT src, dst, source FROM edges ORDER BY src, dst`) + "#" + rawRows(t, s, `SELECT count(*) FROM chunks_fts`)
	}
	t.Run("two chunks re-key to one id", func(t *testing.T) {
		s := openAt(t, ":memory:")
		a := charDoc("a.md", "")
		// two chunks cannot be written with one ord and text, so force it in the table
		charPut(t, s, a, []knowledge.Chunk{charChunk("a.md", 0, nil, "", "same"), charChunk("a.md", 1, nil, "", "other")},
			charEdge("doc:a.md", "tag:q", knowledge.Tagged, 1, "a.md"))
		if _, err := s.db.Exec(`UPDATE chunks SET ord = 0 WHERE ord = 1`); err != nil {
			t.Fatal(err)
		}
		if _, err := s.db.Exec(`UPDATE chunks SET text = 'same'`); err != nil {
			t.Fatal(err)
		}
		before := snapshot(s)
		err := s.MoveDoc(context.Background(), "a.md", charDoc("b.md", ""))
		if err == nil || !strings.Contains(err.Error(), "chunks at ord 0 re-key to the same id ") {
			t.Fatalf("err = %v", err)
		}
		if after := snapshot(s); after != before {
			t.Errorf("state changed on error:\n%s\n%s", before, after)
		}
	})
	t.Run("re-keyed id belongs to a third document", func(t *testing.T) {
		s := openAt(t, ":memory:")
		a, third := charDoc("a.md", ""), charDoc("c.md", "")
		charPut(t, s, a, []knowledge.Chunk{charChunk("a.md", 0, nil, "", "body")})
		charPut(t, s, third, []knowledge.Chunk{charChunk("c.md", 0, nil, "", "body")})
		// give the third document's chunk the id that a.md's chunk would get at b.md
		want := knowledge.NewChunkID("b.md", 0, "body")
		if _, err := s.db.Exec(`UPDATE chunks SET id = ? WHERE doc = 'c.md'`, want[:]); err != nil {
			t.Fatal(err)
		}
		before := snapshot(s)
		err := s.MoveDoc(context.Background(), "a.md", charDoc("b.md", ""))
		if err == nil || !strings.Contains(err.Error(), `chunk 0 re-keys to id `) || !strings.Contains(err.Error(), `of "c.md"`) {
			t.Fatalf("err = %v", err)
		}
		if after := snapshot(s); after != before {
			t.Errorf("state changed on error")
		}
	})
	t.Run("stored heading is not JSON", func(t *testing.T) {
		s := openAt(t, ":memory:")
		charPut(t, s, charDoc("a.md", ""), []knowledge.Chunk{charChunk("a.md", 0, []string{"H"}, "", "body")})
		if _, err := s.db.Exec(`UPDATE chunks SET heading = 'not json'`); err != nil {
			t.Fatal(err)
		}
		before := snapshot(s)
		err := s.MoveDoc(context.Background(), "a.md", charDoc("b.md", ""))
		if err == nil || !strings.HasPrefix(err.Error(), "sqlite: move \"a.md\" to \"b.md\": read chunks: heading: ") {
			t.Fatalf("err = %v", err)
		}
		if after := snapshot(s); after != before {
			t.Errorf("state changed on error")
		}
	})
}

func TestMoveDocWithoutChunks(t *testing.T) {
	s := openAt(t, ":memory:")
	charPut(t, s, charDoc("a.md", ""), nil, charEdge("doc:a.md", "tag:q", knowledge.Tagged, 1, "a.md"))
	if err := s.MoveDoc(context.Background(), "a.md", charDoc("b.md", "")); err != nil {
		t.Fatal(err)
	}
	if got := rawRows(t, s, `SELECT src, dst, source FROM edges`); got != "doc:b.md|tag:q|b.md" {
		t.Errorf("edges = %q", got)
	}
	if got := rawRows(t, s, `SELECT count(*) FROM chunks`); got != "0" {
		t.Errorf("chunks = %s", got)
	}
}
