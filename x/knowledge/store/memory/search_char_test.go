package memory_test

import (
	"crypto/sha256"
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/knowledge"
)

// within runs f and fails the test if it has not returned after the deadline, so that a loop that stops ending is a failure
// and not a hang until go test's own timeout.
func within(t *testing.T, f func()) {
	t.Helper()
	const deadline = 20 * time.Second
	done := make(chan struct{})
	go func() { defer close(done); f() }()
	select {
	case <-done:
	case <-time.After(deadline):
		t.Fatalf("did not finish within %v", deadline)
	}
}

func searchDoc(id, kind, scope string) knowledge.Doc {
	return knowledge.Doc{
		ID: knowledge.DocID(id), Scope: scope, Path: "/ws/" + id, Kind: kind, Title: id,
		Size: 10, MTime: time.Unix(1700000000, 0), Hash: sha256.Sum256([]byte(id)), Weight: 1,
	}
}

func putSearch(t *testing.T, s knowledge.Store, id, kind, scope string, chunks ...[3]string) {
	t.Helper()
	d := searchDoc(id, kind, scope)
	var cs []knowledge.Chunk
	for i, c := range chunks { // heading, symbol, text
		var heading []string
		if c[0] != "" {
			heading = []string{c[0]}
		}
		cs = append(cs, knowledge.Chunk{
			ID: knowledge.NewChunkID(d.ID, i, c[2]), Doc: d.ID, Ord: i, Heading: heading, Symbol: c[1], Lines: [2]int{1, 2},
			Text: c[2], Hash: sha256.Sum256([]byte(c[2])), Tokens: 3,
		})
	}
	if err := s.PutDoc(t.Context(), knowledge.DocUpdate{Doc: d, Chunks: cs}); err != nil {
		t.Fatal(err)
	}
}

type lexQuery struct {
	name  string
	terms []string
	k     int
	f     knowledge.Filter
}

// searchLexReport describes the hits of each query: document, ordinal, score to 9 digits, matched terms.
func searchLexReport(t *testing.T, s knowledge.Store, queries []lexQuery) string {
	var b strings.Builder
	for _, q := range queries {
		hits, err := s.SearchLex(t.Context(), knowledge.LexQuery{Terms: q.terms}, q.k, q.f)
		fmt.Fprintf(&b, "%s: %d hits err=%v\n", q.name, len(hits), err)
		for _, h := range hits {
			ord := -1
			cs, _ := s.DocChunks(t.Context(), h.Doc)
			for _, c := range cs {
				if c.ID == h.Chunk {
					ord = c.Ord
				}
			}
			fmt.Fprintf(&b, "  %s#%d %.9g %v\n", h.Doc, ord, h.Score, h.Matched)
		}
	}
	return b.String()
}

// TestSearchLexCharacterisation pins the ranking of SearchLex (documents, ordinals, scores to 9 digits, matched terms)
// on a small corpus for queries that reach each of its branches, against testdata/search_lex.golden (set
// SEARCHLEX_GOLDEN_UPDATE=1 to rewrite it after an intended change): single and several terms, a term in no chunk, a term
// in every chunk (idf floored at 1e-6), a repeated term, heading, symbol, path and body weights, k limits, every filter
// kind, and ties broken by document then ordinal.
func TestSearchLexCharacterisation(t *testing.T) {
	s := open(t)
	putSearch(t, s, "docs/alpha.md", "md", "ws", [3]string{"Alpha engine", "", "the engine turns the shaft and the shaft turns the wheel common"},
		[3]string{"", "", "wheel bearing notes the wheel common"})
	putSearch(t, s, "docs/beta.md", "md", "ws", [3]string{"", "", "engine engine engine the common"}, [3]string{"Wheel", "Spin", "the common"})
	putSearch(t, s, "src/gamma.go", "go", "code", [3]string{"", "Engine", "func the engine common"}, [3]string{"", "Wheel", "the wheel common"})
	putSearch(t, s, "src/tie1.go", "go", "code", [3]string{"", "", "the same words here common"})
	putSearch(t, s, "src/tie2.go", "go", "code", [3]string{"", "", "the same words here common"})
	putSearch(t, s, "src/twin.go", "go", "code", [3]string{"", "", "twin chunk common"}, [3]string{"", "", "twin chunk common"})
	putSearch(t, s, "other/delta.txt", "text", "ws", [3]string{"", "", "the rare zebra the common"})

	none := knowledge.Filter{}
	queries := []lexQuery{
		{"engine", []string{"engine"}, 10, none},
		{"wheel", []string{"wheel"}, 10, none},
		{"engine wheel", []string{"engine", "wheel"}, 10, none},
		{"engine repeated", []string{"engine", "engine"}, 10, none},
		{"rare zebra", []string{"zebra"}, 10, none},
		{"common (in every chunk: idf floor)", []string{"common"}, 10, none},
		{"the (a stop word)", []string{"the"}, 10, none},
		{"missing term", []string{"nonexistent"}, 10, none},
		{"missing and present", []string{"nonexistent", "zebra"}, 10, none},
		{"same words (ties)", []string{"same"}, 10, none},
		{"twin chunks of one document (tie by ordinal)", []string{"twin"}, 10, none},
		{"k=1", []string{"engine", "wheel"}, 1, none},
		{"k=3", []string{"engine", "wheel"}, 3, none},
		{"k=0", []string{"engine"}, 0, none},
		{"no terms", nil, 10, none},
		{"filter In", []string{"engine", "wheel"}, 10, knowledge.Filter{In: []string{"docs/"}}},
		{"filter Kinds", []string{"engine", "wheel"}, 10, knowledge.Filter{Kinds: []string{"go"}}},
		{"filter Scopes", []string{"engine", "wheel"}, 10, knowledge.Filter{Scopes: []string{"code"}}},
		{"filter Not", []string{"engine", "wheel"}, 10, knowledge.Filter{Not: []knowledge.DocID{"docs/beta.md"}}},
		{"filter excludes all", []string{"engine"}, 10, knowledge.Filter{Kinds: []string{"text"}}},
		{"path term", []string{"gamma"}, 10, none},
	}
	var got string
	within(t, func() { got = searchLexReport(t, s, queries) })
	if os.Getenv("SEARCHLEX_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/search_lex.golden", []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/search_lex.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(got, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("SearchLex differs from testdata/search_lex.golden:\n--- got ---\n%s--- want ---\n%s", got, want)
	}
}
