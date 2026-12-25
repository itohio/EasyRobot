package retrieve

import (
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/store/memory"
)

func hitsCorpus(t *testing.T) knowledge.Store {
	t.Helper()
	s := memory.New()
	t.Cleanup(func() { s.Close() })
	noHeading := doc("code/pkg/p.go",
		sec{symbol: "pkg.Comet", text: "func Comet() { /* comet tail */ }"},
	).definesSym("pkg.Comet").prop("package", "pkg")
	noHeading.u.Chunks[0].Heading = nil
	load(t, s,
		doc("notes/a.md",
			sec{heading: "Orbit", text: "the comet orbit is long " + filler(5)},
			sec{heading: "Tail", text: "comet tail points away " + filler(5)},
		).weight(0.5).prop("status", "Deprecated"),
		doc("notes/new.md", sec{text: "comet notes " + filler(5)}).prop("supersedes", "old").prop("updated", "2024-05-01"),
		doc("notes/old.md", sec{text: "comet old notes " + filler(5)}).prop("updated", "2020-01-01"),
		noHeading,
		doc("notes/linked.md", sec{text: filler(5)}).links("notes/new.md"),
		doc("notes/long.md", sec{heading: "Zebra", text: filler(60) + " zebra stripes " + filler(60)}),
	)
	return s
}

// describeHits renders the hits of a query: per hit its fields (score and signals to four decimals, which is far
// above arm64/amd64 float differences), why, and per section heading, lines, why and snippet.
func describeHits(t *testing.T, q knowledge.Query) string {
	t.Helper()
	res := find(t, newRetriever(hitsCorpus(t)), q)
	var sb strings.Builder
	for _, h := range res.Hits {
		fmt.Fprintf(&sb, "H %s path=%q kind=%q title=%q score=%.4f why=%q", h.Doc, h.Path, h.Kind, h.Title, h.Score, h.Why)
		if h.Signals != nil {
			keys := make([]string, 0, len(h.Signals))
			for k := range h.Signals {
				keys = append(keys, k)
			}
			slices.Sort(keys)
			sb.WriteString(" signals=")
			for _, k := range keys {
				fmt.Fprintf(&sb, "%s:%.4f,", k, h.Signals[k])
			}
		}
		sb.WriteString("\n")
		for _, sc := range h.Sections {
			fmt.Fprintf(&sb, "  S heading=%q lines=%v why=%q snippet=%q\n", sc.Heading, sc.Lines, sc.Why, sc.Snippet)
		}
	}
	return sb.String()
}

var hitsQueries = []struct {
	name string
	q    knowledge.Query
}{
	{"terms, weight, recency, supersedes, status", knowledge.Query{Text: "comet"}},
	{"explain", knowledge.Query{Text: "comet", Explain: true}},
	{"exact symbol", knowledge.Query{Text: "pkg.Comet"}},
	{"file name and graph", knowledge.Query{Text: "new.md"}},
	{"long snippet", knowledge.Query{Text: "zebra"}},
	{"near only", knowledge.Query{Near: []knowledge.DocID{"notes/new.md"}}},
}

// TestHitsCharacterisation pins how run.hits renders the selected candidates: headings joined with " › " (the symbol
// when a chunk has none), the matched terms of each section, the snippet window and its ellipses, the Why entries for
// exact, graph, weight, recency, supersedes and status, and Signals only with Explain.
func TestHitsCharacterisation(t *testing.T) {
	want := map[string]string{
		"terms, weight, recency, supersedes, status": `H code/pkg/p.go path="/ws/code/pkg/p.go" kind="go" title="p" score=1.0000 why=[]
  S heading="pkg.Comet" lines=[1 9] why=["terms: comet"] snippet="func Comet() { /* comet tail */ }"
H notes/new.md path="/ws/notes/new.md" kind="md" title="new" score=0.7397 why=["recency ×1.1"]
  S heading="new" lines=[1 9] why=["terms: comet"] snippet="comet notes lorem ipsum dolor sit amet"
H notes/old.md path="/ws/notes/old.md" kind="md" title="old" score=0.5280 why=["superseded by notes/new.md ×0.8"]
  S heading="old" lines=[1 9] why=["terms: comet"] snippet="comet old notes lorem ipsum dolor sit amet"
H notes/a.md path="/ws/notes/a.md" kind="md" title="a" score=0.3482 why=["weight ×0.5" "status deprecated ×0.8"]
  S heading="a › Orbit" lines=[1 9] why=["terms: comet"] snippet="the comet orbit is long lorem ipsum dolor sit amet"
  S heading="a › Tail" lines=[11 19] why=["terms: comet"] snippet="comet tail points away lorem ipsum dolor sit amet"
`,
		"explain": `H code/pkg/p.go path="/ws/code/pkg/p.go" kind="go" title="p" score=1.0000 why=[] signals=bm25_rank:1.0000,exact:0.0000,fused:1.0000,graph:0.0000,recency:1.0000,status:1.0000,weight:1.0000,
  S heading="pkg.Comet" lines=[1 9] why=["terms: comet"] snippet="func Comet() { /* comet tail */ }"
H notes/new.md path="/ws/notes/new.md" kind="md" title="new" score=0.7397 why=["recency ×1.1"] signals=bm25_rank:3.0000,exact:0.0000,fused:0.6724,graph:0.0000,recency:1.1000,status:1.0000,weight:1.0000,
  S heading="new" lines=[1 9] why=["terms: comet"] snippet="comet notes lorem ipsum dolor sit amet"
H notes/old.md path="/ws/notes/old.md" kind="md" title="old" score=0.5280 why=["superseded by notes/new.md ×0.8"] signals=bm25_rank:5.0000,exact:0.0000,fused:0.6600,graph:0.0000,recency:1.0000,status:0.8000,weight:1.0000,
  S heading="old" lines=[1 9] why=["terms: comet"] snippet="comet old notes lorem ipsum dolor sit amet"
H notes/a.md path="/ws/notes/a.md" kind="md" title="a" score=0.3482 why=["weight ×0.5" "status deprecated ×0.8"] signals=bm25_rank:2.0000,exact:0.0000,fused:0.8705,graph:0.0000,recency:1.0000,status:0.8000,weight:0.5000,
  S heading="a › Orbit" lines=[1 9] why=["terms: comet"] snippet="the comet orbit is long lorem ipsum dolor sit amet"
  S heading="a › Tail" lines=[11 19] why=["terms: comet"] snippet="comet tail points away lorem ipsum dolor sit amet"
`,
		"exact symbol": `H code/pkg/p.go path="/ws/code/pkg/p.go" kind="go" title="p" score=2.0000 why=["defines pkg.Comet"]
  S heading="pkg.Comet" lines=[1 9] why=["terms: pkg.comet, pkg, comet"] snippet="func Comet() { /* comet tail */ }"
H notes/new.md path="/ws/notes/new.md" kind="md" title="new" score=0.0000 why=["recency ×1.1"]
  S heading="new" lines=[1 9] why=["terms: comet"] snippet="comet notes lorem ipsum dolor sit amet"
H notes/old.md path="/ws/notes/old.md" kind="md" title="old" score=0.0000 why=["superseded by notes/new.md ×0.8"]
  S heading="old" lines=[1 9] why=["terms: comet"] snippet="comet old notes lorem ipsum dolor sit amet"
H notes/a.md path="/ws/notes/a.md" kind="md" title="a" score=0.0000 why=["weight ×0.5" "status deprecated ×0.8"]
  S heading="a › Orbit" lines=[1 9] why=["terms: comet"] snippet="the comet orbit is long lorem ipsum dolor sit amet"
  S heading="a › Tail" lines=[11 19] why=["terms: comet"] snippet="comet tail points away lorem ipsum dolor sit amet"
`,
		"file name and graph": `H notes/new.md path="/ws/notes/new.md" kind="md" title="new" score=2.2893 why=["file name new.md" "linked from notes/linked.md" "recency ×1.1"]
  S heading="new" lines=[1 9] why=["terms: new.md, new, md"] snippet="comet notes lorem ipsum dolor sit amet"
H notes/linked.md path="/ws/notes/linked.md" kind="md" title="linked" score=0.1893 why=["links to notes/new.md"]
  S heading="linked" lines=[1 9] why=["terms: md"] snippet="lorem ipsum dolor sit amet"
H notes/old.md path="/ws/notes/old.md" kind="md" title="old" score=0.0000 why=["superseded by notes/new.md ×0.8"]
  S heading="old" lines=[1 9] why=["terms: md"] snippet="comet old notes lorem ipsum dolor sit amet"
`,
		"long snippet": `H notes/long.md path="/ws/notes/long.md" kind="md" title="long" score=1.0000 why=[]
  S heading="long › Zebra" lines=[1 9] why=["terms: zebra"] snippet="…adipiscing elit lorem ipsum dolor sit zebra stripes lorem ipsum dolor sit amet consectetur adipiscing elit lorem ipsum dolor sit amet consectetur adipiscing…"
`,
		"near only": `H notes/linked.md path="/ws/notes/linked.md" kind="md" title="linked" score=0.1893 why=["links to notes/new.md"]
  S heading="linked" lines=[1 9] why=[] snippet="lorem ipsum dolor sit amet"
`,
	}
	for _, c := range hitsQueries {
		if got := describeHits(t, c.q); got != want[c.name] {
			t.Errorf("%s:\n got\n%s want\n%s", c.name, got, want[c.name])
		}
	}
}

// A weight above 1 is explained like one below it.
func TestHitsExplainsAWeightAboveOne(t *testing.T) {
	s := memory.New()
	t.Cleanup(func() { s.Close() })
	load(t, s, doc("w/heavy.md", sec{text: "comet tail " + filler(10)}).weight(2), doc("w/plain.md", sec{text: "comet tail " + filler(10)}))
	res := find(t, newRetriever(s), knowledge.Query{Text: "comet"})
	if got := hitOf(t, res, "w/heavy.md").Why; !slices.Equal(got, []string{"weight ×2"}) {
		t.Errorf("heavy why %q", got)
	}
	if got := hitOf(t, res, "w/plain.md").Why; len(got) != 0 {
		t.Errorf("plain why %q, want none", got)
	}
}
