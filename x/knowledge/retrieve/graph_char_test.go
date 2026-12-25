package retrieve

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/knowledge"
	"github.com/itohio/EasyRobot/x/knowledge/store/memory"
)

// step is the scripted answer of one Neighbors call, by call order.
type step struct {
	edges []knowledge.Edge
	err   error
}

// graphFake scripts Store.Neighbors and logs every Neighbors, Degree and
// GetDoc call in order; everything else is the wrapped memory store.
type graphFake struct {
	knowledge.Store
	script  []step
	degrees map[knowledge.DocID]int
	degErr  map[knowledge.DocID]error
	docErr  map[knowledge.DocID]error
	log     []string
	calls   int
}

func (g *graphFake) Neighbors(_ context.Context, from []knowledge.NodeID, kinds []knowledge.EdgeKind, dir knowledge.Direction, limit int) ([]knowledge.Edge, error) {
	i := g.calls
	g.calls++
	nodes := make([]string, len(from))
	for j, n := range from {
		nodes[j] = string(n)
	}
	ks := make([]string, len(kinds))
	for j, k := range kinds {
		ks[j] = k.String()
	}
	g.log = append(g.log, fmt.Sprintf("Neighbors nodes=%v kinds=%v dir=%d limit=%d", nodes, ks, dir, limit))
	if i >= len(g.script) {
		return nil, fmt.Errorf("unscripted Neighbors call %d", i)
	}
	return g.script[i].edges, g.script[i].err
}

func (g *graphFake) Degree(_ context.Context, n knowledge.NodeID) (int, error) {
	g.log = append(g.log, "Degree "+string(n))
	id := knowledge.DocID(n.Value())
	if err := g.degErr[id]; err != nil {
		return 0, err
	}
	return g.degrees[id], nil
}

func (g *graphFake) GetDoc(ctx context.Context, id knowledge.DocID) (knowledge.Doc, bool, error) {
	g.log = append(g.log, "GetDoc "+string(id))
	if err := g.docErr[id]; err != nil {
		return knowledge.Doc{}, false, err
	}
	return g.Store.GetDoc(ctx, id)
}

func ed(from, to knowledge.NodeID, kind knowledge.EdgeKind, w float32, src knowledge.DocID) knowledge.Edge {
	return knowledge.Edge{From: from, To: to, Kind: kind, Weight: w, Source: src}
}

func dn(id string) knowledge.NodeID { return knowledge.DocNode(knowledge.DocID(id)) }

// graphCorpus: s1 > s2 > s3 match "quantum"; the rest are graph-only.
func graphCorpus(t *testing.T) knowledge.Store {
	t.Helper()
	s := memory.New()
	t.Cleanup(func() { _ = s.Close() })
	load(t, s,
		doc("s/s1.md", sec{text: "quantum quantum quantum " + filler(10)}),
		doc("s/s2.md", sec{text: "quantum quantum " + filler(14)}),
		doc("s/s3.md", sec{text: "quantum " + filler(30)}),
		doc("n/n1.md", sec{text: filler(11)}),
		doc("n/n5.md", sec{text: filler(12)}),
		doc("n/n6.md", sec{text: filler(13)}),
		doc("n/n7.go", sec{text: filler(15)}),
		doc("n/n8.md", sec{text: filler(16)}),
		doc("n/n9.md", sec{text: filler(17)}),
	)
	return s
}

// fullScript is the four store round-trips of a complete expansion.
func fullScript() []step {
	return []step{
		{edges: []knowledge.Edge{ // 1: LinksTo, Both
			ed(dn("s/s1.md"), dn("n/n1.md"), knowledge.LinksTo, 1, "s/s1.md"),
			ed(dn("n/n2.md"), dn("s/s1.md"), knowledge.LinksTo, 3, "n/n2.md"),
			ed(dn("s/s1.md"), dn("n/n1.md"), knowledge.LinksTo, 5, "s/s1.md"), // duplicate neighbour
			ed(dn("s/s1.md"), dn("s/s1.md"), knowledge.LinksTo, 9, "s/s1.md"), // self loop
			ed(dn("s/s1.md"), dn("s/s2.md"), knowledge.LinksTo, 2, "s/s1.md"), // seed to seed
			ed(dn("s/s1.md"), knowledge.TagNode("t"), knowledge.LinksTo, 9, "s/s1.md"),
			ed(dn("n/n3.md"), dn("n/n4.md"), knowledge.LinksTo, 9, "n/n3.md"), // touches no seed
			ed(dn("s/s2.md"), dn("n/n5.md"), knowledge.LinksTo, 1, "s/s2.md"),
		}},
		{edges: []knowledge.Edge{ // 2: Mentions+Defines, Out
			ed(dn("s/s1.md"), knowledge.IDNode("a"), knowledge.Mentions, 1, "s/s1.md"),
			ed(dn("s/s1.md"), knowledge.IDNode("a"), knowledge.Mentions, 1, "s/s1.md"),
			ed(dn("s/s2.md"), knowledge.IDNode("a"), knowledge.Mentions, 1, "s/s2.md"),
			ed(dn("s/s1.md"), knowledge.SymNode("S"), knowledge.Defines, 1, "s/s1.md"),
			ed(dn("s/s1.md"), knowledge.PkgNode("foo"), knowledge.Mentions, 1, "s/s1.md"),
			ed(dn("s/s1.md"), knowledge.TagNode("t"), knowledge.Mentions, 1, "s/s1.md"),
			ed(dn("s/s1.md"), knowledge.IDNode("q"), knowledge.LinksTo, 1, "s/s1.md"),  // wrong kind
			ed(dn("n/n3.md"), knowledge.IDNode("z"), knowledge.Mentions, 1, "n/n3.md"), // not a seed
			ed(dn("s/s2.md"), knowledge.IDNode("c"), knowledge.Defines, 1, "s/s2.md"),
		}},
		{edges: []knowledge.Edge{ // 3: Defines, In: who defines the mentioned ids
			ed(dn("n/n6.md"), knowledge.IDNode("a"), knowledge.Defines, 4, "n/n6.md"),
			ed(knowledge.MissingNode("m"), knowledge.IDNode("a"), knowledge.Defines, 2, "n/n7.go"), // doc taken from Source
			ed(knowledge.MissingNode("m"), knowledge.IDNode("a"), knowledge.Defines, 9, ""),        // no doc at all
			ed(dn("s/s1.md"), knowledge.IDNode("a"), knowledge.Defines, 1.5, "s/s1.md"),
		}},
		{edges: []knowledge.Edge{ // 4: Mentions, In: who mentions the defined ids
			ed(dn("n/n8.md"), knowledge.IDNode("c"), knowledge.Mentions, 1, "n/n8.md"),
			ed(dn("n/n8.md"), knowledge.SymNode("S"), knowledge.Mentions, 1, "n/n8.md"),
		}},
	}
}

func runGraph(t *testing.T, g *graphFake, q knowledge.Query, opts ...Option) (knowledge.Result, error) {
	t.Helper()
	return New(g, opts...).Find(context.Background(), q)
}

func graphLog(g *graphFake) []string {
	var out []string
	for _, l := range g.log {
		if strings.HasPrefix(l, "Neighbors") || strings.HasPrefix(l, "Degree") {
			out = append(out, l)
		}
	}
	return out
}

func TestExpandCharacterisationFull(t *testing.T) {
	g := &graphFake{
		Store:   graphCorpus(t),
		script:  fullScript(),
		degrees: map[knowledge.DocID]int{"n/n1.md": 1, "n/n5.md": 4, "n/n6.md": 7, "s/s1.md": 2, "s/s2.md": 3},
	}
	q := knowledge.Query{Text: "quantum", Explain: true, Filter: knowledge.Filter{Kinds: []string{"md"}}}
	res, err := runGraph(t, g, q, WithGraphSeeds(2), WithNeighbors(3), WithBeta(0.3), WithMaxPerFolder(10))
	if err != nil {
		t.Fatal(err)
	}

	wantCalls := []string{
		"Neighbors nodes=[doc:s/s1.md doc:s/s2.md] kinds=[links] dir=3 limit=12",
		"Neighbors nodes=[doc:s/s1.md doc:s/s2.md] kinds=[mentions defines] dir=1 limit=0",
		"Neighbors nodes=[id:A] kinds=[defines] dir=2 limit=6",
		"Neighbors nodes=[id:C sym:S] kinds=[mentions] dir=2 limit=6",
	}
	var gotCalls []string
	for _, l := range graphLog(g) {
		if strings.HasPrefix(l, "Neighbors") {
			gotCalls = append(gotCalls, l)
		}
	}
	if !slices.Equal(gotCalls, wantCalls) {
		t.Fatalf("Neighbors calls:\n got %q\nwant %q", gotCalls, wantCalls)
	}
	wantLog := append(slices.Clone(wantCalls),
		"Degree doc:n/n6.md", "Degree doc:s/s2.md", "Degree doc:n/n1.md", // s1's three kept
		"Degree doc:s/s1.md", "Degree doc:n/n5.md") // s2's: n6 already cached
	if got := graphLog(g); !slices.Equal(got, wantLog) {
		t.Fatalf("call log:\n got %q\nwant %q", got, wantLog)
	}

	s1, s2 := hitOf(t, res, "s/s1.md"), hitOf(t, res, "s/s2.md")
	f1, f2 := s1.Signals["fused"], s2.Signals["fused"]
	if !(f1 > f2 && f2 > 0) {
		t.Fatalf("fused s1=%v s2=%v", f1, f2)
	}
	boost := func(score float64, deg int) float64 { return 0.3 * score / math.Log2(2+float64(deg)) }
	wantGraph := map[string]float64{
		"s/s1.md": boost(f2, 2), // from s2
		"s/s2.md": boost(f1, 3), // from s1
		"n/n6.md": boost(f1, 7) + boost(f2, 7),
		"n/n1.md": boost(f1, 1),
		"n/n5.md": boost(f2, 4),
	}
	for id, want := range wantGraph {
		h := hitOf(t, res, id)
		if !near(h.Signals["graph"], want) {
			t.Errorf("%s graph = %v, want %v", id, h.Signals["graph"], want)
		}
	}
	wantWhy := map[string][]string{
		"s/s1.md": {"links to s/s2.md"}, // the 2-hop proposal of the same doc is a duplicate
		"s/s2.md": {"linked from s/s1.md"},
		"n/n6.md": {"defines A mentioned in s/s1.md", "defines A mentioned in s/s2.md"},
		"n/n1.md": {"linked from s/s1.md"},
		"n/n5.md": {"linked from s/s2.md"},
	}
	for id, want := range wantWhy {
		h := hitOf(t, res, id)
		var got []string
		for _, w := range h.Why {
			if strings.Contains(w, "linked from") || strings.Contains(w, "links to") || strings.Contains(w, "defines") || strings.Contains(w, "mentions") {
				got = append(got, w)
			}
		}
		if !slices.Equal(got, want) {
			t.Errorf("%s graph Why = %q, want %q", id, got, want)
		}
	}
	for _, id := range []string{"n/n2.md", "n/n7.go", "n/n8.md", "n/n9.md", "n/n3.md"} {
		if rankOf(res, id) >= 0 {
			t.Errorf("%s must not be a hit: %v", id, hitIDs(res))
		}
	}
}

func TestExpandCharacterisationNearAndNoOps(t *testing.T) {
	t.Run("disabled", func(t *testing.T) {
		for name, tc := range map[string]struct {
			q    knowledge.Query
			opts []Option
		}{
			"beta0":      {knowledge.Query{Text: "quantum"}, []Option{WithBeta(0)}},
			"neighbors0": {knowledge.Query{Text: "quantum"}, []Option{WithNeighbors(0)}},
			"neighborsN": {knowledge.Query{Text: "quantum"}, []Option{WithNeighbors(-3)}},
			"noseeds":    {knowledge.Query{Text: "nosuchterm"}, nil},
			"seeds0":     {knowledge.Query{Text: "quantum"}, []Option{WithGraphSeeds(0)}},
		} {
			g := &graphFake{Store: graphCorpus(t)}
			if _, err := runGraph(t, g, tc.q, tc.opts...); err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			if g.calls != 0 {
				t.Errorf("%s: %d Neighbors calls, want 0", name, g.calls)
			}
		}
	})

	t.Run("near seeds at the top score, excluded as neighbours", func(t *testing.T) {
		g := &graphFake{
			Store:   graphCorpus(t),
			degrees: map[knowledge.DocID]int{"n/n1.md": 1},
			script: []step{
				{edges: []knowledge.Edge{
					ed(dn("s/s1.md"), dn("n/n1.md"), knowledge.LinksTo, 1, "s/s1.md"),
					ed(dn("s/s1.md"), dn("n/n9.md"), knowledge.LinksTo, 1, "s/s1.md"), // the Near doc
					ed(dn("n/n9.md"), dn("n/n5.md"), knowledge.LinksTo, 1, "n/n9.md"),
				}},
				{}, // Out: nothing
			},
		}
		q := knowledge.Query{Text: "quantum", Explain: true, Near: []knowledge.DocID{"n/n9.md"}}
		res, err := runGraph(t, g, q, WithGraphSeeds(1), WithNeighbors(5), WithMaxPerFolder(10))
		if err != nil {
			t.Fatal(err)
		}
		wantNodes := "Neighbors nodes=[doc:s/s1.md doc:n/n9.md] kinds=[links] dir=3 limit=20"
		if got := graphLog(g)[0]; got != wantNodes {
			t.Fatalf("first call %q, want %q", got, wantNodes)
		}
		if g.calls != 2 {
			t.Fatalf("%d Neighbors calls, want 2 (no 2-hop with no ids)", g.calls)
		}
		if rankOf(res, "n/n9.md") >= 0 {
			t.Fatalf("near doc returned: %v", hitIDs(res))
		}
		if slices.Contains(g.log, "GetDoc n/n9.md") {
			t.Fatalf("near doc was looked up as a neighbour: %q", g.log)
		}
		s1 := hitOf(t, res, "s/s1.md")
		n1 := hitOf(t, res, "n/n1.md")
		n5 := hitOf(t, res, "n/n5.md")
		// Near doc is scored as the top seed: n5 gets exactly the s1 score.
		if !near(n5.Signals["graph"], 0.3*s1.Signals["fused"]/math.Log2(2)) {
			t.Errorf("n5 graph = %v, want %v", n5.Signals["graph"], 0.3*s1.Signals["fused"]/math.Log2(2))
		}
		if !near(n1.Signals["graph"], 0.3*s1.Signals["fused"]/math.Log2(3)) {
			t.Errorf("n1 graph = %v", n1.Signals["graph"])
		}
		if len(n5.Why) == 0 || !hasWhy(n5.Why, "linked from n/n9.md") {
			t.Errorf("n5 Why = %q", n5.Why)
		}
	})

	t.Run("near-only query uses a rank-1 score", func(t *testing.T) {
		g := &graphFake{
			Store: graphCorpus(t),
			script: []step{
				{edges: []knowledge.Edge{ed(dn("n/n9.md"), dn("n/n5.md"), knowledge.LinksTo, 1, "n/n9.md")}},
				{},
			},
		}
		res, err := runGraph(t, g, knowledge.Query{Explain: true, Near: []knowledge.DocID{"n/n9.md"}})
		if err != nil {
			t.Fatal(err)
		}
		h := hitOf(t, res, "n/n5.md")
		if !near(h.Signals["graph"], 0.3*1.0/math.Log2(2)) {
			t.Errorf("graph = %v, want 0.3", h.Signals["graph"])
		}
	})
}

func TestExpandCharacterisationCapAndOrder(t *testing.T) {
	// One seed, cap 2: weights pick the neighbours; on equal weight links come
	// before 2-hop; a filtered or missing neighbour does not use a slot and
	// costs no Degree call.
	g := &graphFake{
		Store: graphCorpus(t),
		script: []step{
			{edges: []knowledge.Edge{
				ed(dn("s/s1.md"), dn("n/n1.md"), knowledge.LinksTo, 2, "s/s1.md"),
				ed(dn("s/s1.md"), dn("n/n7.go"), knowledge.LinksTo, 9, "s/s1.md"), // filtered out
				ed(dn("s/s1.md"), dn("n/n2.md"), knowledge.LinksTo, 8, "s/s1.md"), // not indexed
				ed(dn("s/s1.md"), dn("n/n5.md"), knowledge.LinksTo, 1, "s/s1.md"),
			}},
			{edges: []knowledge.Edge{ed(dn("s/s1.md"), knowledge.IDNode("a"), knowledge.Mentions, 1, "s/s1.md")}},
			{edges: []knowledge.Edge{
				ed(dn("n/n6.md"), knowledge.IDNode("a"), knowledge.Defines, 2, "n/n6.md"),
				ed(dn("n/n8.md"), knowledge.IDNode("a"), knowledge.Defines, 1, "n/n8.md"),
			}},
		},
	}
	q := knowledge.Query{Text: "quantum", Filter: knowledge.Filter{Kinds: []string{"md"}}}
	res, err := runGraph(t, g, q, WithGraphSeeds(1), WithNeighbors(2), WithMaxPerFolder(10))
	if err != nil {
		t.Fatal(err)
	}
	var gets []string
	for _, l := range g.log {
		if !strings.HasPrefix(l, "Neighbors") {
			gets = append(gets, l)
		}
	}
	// n7 (w9, filtered), n2 (w8, missing), then n1 and n6 (both w2: link first).
	want := []string{"GetDoc n/n7.go", "GetDoc n/n2.md", "GetDoc n/n1.md", "Degree doc:n/n1.md", "GetDoc n/n6.md", "Degree doc:n/n6.md"}
	// Later lookups (hit rendering) are in map order: only their set is stable.
	tail := slices.Clone(gets[min(len(gets), len(want)):])
	slices.Sort(tail)
	if wantTail := []string{"GetDoc s/s1.md", "GetDoc s/s2.md", "GetDoc s/s3.md"}; !slices.Equal(tail, wantTail) {
		t.Fatalf("post-expand lookups %q, want %q", tail, wantTail)
	}
	gets = gets[:min(len(gets), len(want))]
	if !slices.Equal(gets, want) {
		t.Fatalf("lookups:\n got %q\nwant %q", gets, want)
	}
	for _, id := range []string{"n/n1.md", "n/n6.md"} {
		hitOf(t, res, id)
	}
	for _, id := range []string{"n/n5.md", "n/n8.md"} {
		if rankOf(res, id) >= 0 {
			t.Errorf("%s over the cap: %v", id, hitIDs(res))
		}
	}
	if g.calls != 3 {
		t.Errorf("%d Neighbors calls, want 3 (no Mentions hop: nothing defined)", g.calls)
	}
}

func TestExpandCharacterisationErrors(t *testing.T) {
	boom := errors.New("boom")
	cases := []struct {
		name   string
		mut    func(g *graphFake)
		want   string
		logLen int // number of Neighbors calls made
	}{
		{"links", func(g *graphFake) { g.script[0] = step{err: boom} }, "retrieve: link neighbours: boom", 1},
		{"seed ids", func(g *graphFake) { g.script[1] = step{err: boom} }, "retrieve: seed ids: boom", 2},
		{"defines hop", func(g *graphFake) { g.script[2] = step{err: boom} }, "retrieve: defines neighbours: boom", 3},
		{"mentions hop", func(g *graphFake) { g.script[3] = step{err: boom} }, "retrieve: mentions neighbours: boom", 4},
		{"get doc", func(g *graphFake) { g.docErr = map[knowledge.DocID]error{"n/n6.md": boom} }, "retrieve: get doc n/n6.md: boom", 4},
		{"degree", func(g *graphFake) { g.degErr = map[knowledge.DocID]error{"n/n6.md": boom} }, "retrieve: degree of n/n6.md: boom", 4},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			g := &graphFake{Store: graphCorpus(t), script: fullScript()}
			tc.mut(g)
			q := knowledge.Query{Text: "quantum", Filter: knowledge.Filter{Kinds: []string{"md"}}}
			res, err := runGraph(t, g, q, WithGraphSeeds(2), WithNeighbors(3), WithMaxPerFolder(10))
			if err == nil || err.Error() != tc.want {
				t.Fatalf("err = %v, want %q", err, tc.want)
			}
			if !errors.Is(err, boom) {
				t.Errorf("error does not wrap the cause: %v", err)
			}
			if len(res.Hits) != 0 {
				t.Errorf("hits with error: %v", hitIDs(res))
			}
			if g.calls != tc.logLen {
				t.Errorf("%d Neighbors calls, want %d", g.calls, tc.logLen)
			}
			if tc.name == "degree" || tc.name == "get doc" {
				// Stops at the first failing lookup: nothing after it.
				last := g.log[len(g.log)-1]
				if !strings.HasSuffix(last, "n/n6.md") {
					t.Errorf("last call %q, want the failing lookup of n6", last)
				}
			}
		})
	}
}
