package qnet

import (
	"fmt"
	"hash/fnv"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// Characterisation of PlanMemory: explicit plans for hand-built graphs, the
// Claim call sequence, the claim errors, and a seeded corpus of random graphs
// and backends whose plans are hashed.

type planFake struct {
	name  string
	claim func(ls []Layer) int
	log   *[]string
}

func (b *planFake) Name() string { return b.name }
func (b *planFake) Claim(ls []Layer) int {
	c := b.claim(ls)
	*b.log = append(*b.log, fmt.Sprintf("%s:%d:%d", b.name, len(ls), c))
	return c
}
func (b *planFake) Run([]Layer, []int8, []int8) error { return nil }

func claimN(n int) func([]Layer) int { return func([]Layer) int { return n } }

// claimKinds claims n layers when the first layer's kind is k.
func claimKinds(k Kind, n int) func([]Layer) int {
	return func(ls []Layer) int {
		if ls[0].Kind == k {
			return n
		}
		return 0
	}
}

func pq() Quant { return Quant{Scale: 0.05, ZP: 1} }

func pRelu(s qi8.Shape, from ...int) Layer {
	return Layer{Kind: ReLU, From: from, In: s, Out: s, InQ: pq(), OutQ: pq()}
}

func pConv(in qi8.Shape, outC int, from ...int) Layer {
	l := Layer{Kind: Conv2D, From: from, In: in, Out: qi8.Shape{C: outC}, InQ: pq(), OutQ: pq(),
		KH: 1, KW: 1, StrideH: 1, StrideW: 1, Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127}
	l.Out, _ = l.OutShape()
	return l
}

func pReshape(in, out qi8.Shape, from ...int) Layer {
	return Layer{Kind: Reshape, From: from, In: in, Out: out, InQ: pq(), OutQ: pq()}
}

func pConst(s qi8.Shape) Layer {
	return Layer{Kind: Const, In: s, Out: s, InQ: pq(), OutQ: pq(), Weights: make([]int8, s.Len())}
}

func pAdd(s qi8.Shape, a, b int) Layer {
	return Layer{Kind: Add, From: []int{a, b}, In: s, Out: s, InQ: pq(), In2Q: pq(), OutQ: pq(), ActMin: -128, ActMax: 127}
}

func planText(p *MemPlan) string {
	var sb strings.Builder
	for _, s := range p.Segments {
		name := "cpu"
		if s.Backend != nil {
			name = s.Backend.Name()
		}
		fmt.Fprintf(&sb, "seg %s %d+%d\n", name, s.First, s.Count)
	}
	fmt.Fprintf(&sb, "scratch %v\nout %v\npersistent %d activations %d size %d\n", p.Scratch, p.Out, p.Persistent, p.Activations, p.Size())
	return sb.String()
}

func mustPlan(t *testing.T, g *Graph, bs ...Backend) *MemPlan {
	t.Helper()
	p, err := PlanMemory(g, bs...)
	if err != nil {
		t.Fatal(err)
	}
	return p
}

func TestPlanMemoryErrors(t *testing.T) {
	var log []string
	bk := &planFake{name: "b", claim: claimN(1), log: &log}
	if _, err := PlanMemory(&Graph{}, bk); err != ErrEmpty || len(log) != 0 {
		t.Fatalf("empty: %v, claims %v", err, log)
	}
	s := qi8.Shape{H: 2, W: 2, C: 3}
	bad := pRelu(s)
	bad.OutQ = Quant{Scale: 2, ZP: 0}
	if _, err := PlanMemory(&Graph{Layers: []Layer{pRelu(s), bad}}, bk); err != ErrQuant || len(log) != 0 {
		t.Fatalf("invalid layer: %v, claims %v", err, log)
	}
	if _, err := PlanMemory(&Graph{Layers: []Layer{pRelu(s)}, Outputs: []int{}}); err != ErrShape {
		t.Fatalf("outputs: %v", err)
	}
	if _, err := PlanMemory(&Graph{Layers: []Layer{pRelu(s)}, Outputs: []int{1}}); err != ErrShape {
		t.Fatalf("outputs: %v", err)
	}
}

func TestPlanMemoryClaims(t *testing.T) {
	s := qi8.Shape{H: 2, W: 2, C: 3}
	chain := func() *Graph {
		return &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s), pRelu(s)}}
	}
	cases := []struct {
		name  string
		g     *Graph
		claim func([]Layer) int
		err   error
		log   string
	}{
		{"negative", chain(), claimN(-1), ErrClaim, "b:4:-1"},
		{"past end", chain(), claimN(5), ErrClaim, "b:4:5"},
		{"whole chain", chain(), claimN(4), nil, "b:4:4"},
		{"exactly the rest", chain(), func(ls []Layer) int {
			if len(ls) == 4 {
				return 1
			}
			return len(ls)
		}, nil, "b:4:1 b:3:3"},
		{"past end later", chain(), func(ls []Layer) int {
			if len(ls) == 4 {
				return 1
			}
			return len(ls) + 1
		}, ErrClaim, "b:4:1 b:3:4"},
		{"zero claims run alone", chain(), claimN(0), nil, "b:4:0 b:3:0 b:2:0 b:1:0"},
		{"two layer chunks", chain(), claimN(2), nil, "b:4:2 b:2:2"},
		{"three then one", chain(), func(ls []Layer) int { return min(3, len(ls)) }, nil, "b:4:3 b:1:1"},
		{"two inputs", &Graph{Layers: []Layer{pRelu(s), pAdd(s, 0, 0)}}, claimN(2), ErrClaim, "b:2:2"},
		{"skips its predecessor", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s, 0)}}, claimN(3), ErrClaim, "b:3:3"},
		{"reads graph input after first", &Graph{Layers: []Layer{pRelu(s), pRelu(s, -1)}}, claimN(2), ErrClaim, "b:2:2"},
		{"first reads earlier than predecessor", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s, 0)}}, claimKinds(Kind(0), 0), nil, ""},
		{"intermediate read outside", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s), pRelu(s, 1)}}, func(ls []Layer) int {
			if len(ls) == 4 {
				return 3
			}
			return 0
		}, ErrClaim, "b:4:3"},
		{"intermediate read inside only", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s), pRelu(s, 1)}}, func(ls []Layer) int {
			if len(ls) == 4 {
				return 1
			}
			if len(ls) == 3 {
				return 1
			}
			return 0
		}, nil, "b:4:1 b:3:1 b:2:0 b:1:0"},
		{"intermediate is a graph output", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s)}, Outputs: []int{0}}, claimN(2), ErrClaim, "b:3:2"},
		{"last of claim is a graph output", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s)}, Outputs: []int{1}}, func(ls []Layer) int {
			if len(ls) == 3 {
				return 2
			}
			return 0
		}, nil, "b:3:2 b:1:0"},
		{"last of claim read later", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s, 0)}}, func(ls []Layer) int {
			if len(ls) == 3 {
				return 1
			}
			return 0
		}, nil, "b:3:1 b:2:0 b:1:0"},
		{"claim with reader exactly at its end", &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s, 0)}}, func(ls []Layer) int {
			if len(ls) == 3 {
				return 2
			}
			return 0
		}, ErrClaim, "b:3:2"},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			var log []string
			bk := &planFake{name: "b", claim: c.claim, log: &log}
			p, err := PlanMemory(c.g, bk)
			if err != c.err {
				t.Fatalf("err = %v, want %v", err, c.err)
			}
			if err != nil && p != nil {
				t.Fatalf("plan with error: %+v", p)
			}
			if c.log != "" && strings.Join(log, " ") != c.log {
				t.Fatalf("claims %q, want %q", strings.Join(log, " "), c.log)
			}
		})
	}
}

func TestPlanMemoryBackendOrder(t *testing.T) {
	s := qi8.Shape{H: 2, W: 2, C: 3}
	g := &Graph{Layers: []Layer{pRelu(s), pRelu(s), pRelu(s), pRelu(s)}}
	var log []string
	a := &planFake{name: "a", claim: func(ls []Layer) int {
		if len(ls) == 2 {
			return 2
		}
		return 0
	}, log: &log}
	b := &planFake{name: "b", claim: claimN(1), log: &log}
	c := &planFake{name: "c", claim: claimN(3), log: &log}
	p := mustPlan(t, g, a, b, c)
	if got := strings.Join(log, " "); got != "a:4:0 b:4:1 a:3:0 b:3:1 a:2:2" {
		t.Fatalf("claims %q", got)
	}
	var names []string
	for _, sg := range p.Segments {
		names = append(names, fmt.Sprintf("%s%d+%d", sg.Backend.Name(), sg.First, sg.Count))
	}
	if strings.Join(names, " ") != "b0+1 b1+1 a2+2" {
		t.Fatalf("segments %v", names)
	}
	// Segments hold the backend value itself.
	if p.Segments[0].Backend != Backend(b) || p.Segments[2].Backend != Backend(a) {
		t.Fatal("wrong backends in segments")
	}
	// A claim error from the first claimant stops asking the others.
	log = nil
	if _, err := PlanMemory(g, c, a); err != ErrClaim {
		t.Fatalf("err %v", err)
	}
	if got := strings.Join(log, " "); got != "c:4:3 c:1:3" {
		t.Fatalf("claims %q", got)
	}
}

func TestPlanMemoryChainPlan(t *testing.T) {
	in := qi8.Shape{H: 4, W: 4, C: 2}
	l1 := pConv(in, 8)
	l2 := pConv(l1.Out, 2)
	l3 := pConv(l2.Out, 16)
	l4 := pConv(l3.Out, 1)
	g := &Graph{Layers: []Layer{pConv(in, 3), l1, l2, l3, l4}}
	g.Layers[1].In = g.Layers[0].Out
	g.Layers[1].Out, _ = g.Layers[1].OutShape()
	p := mustPlan(t, g)
	want := goldenChain
	if got := planText(p); got != want {
		t.Fatalf("plan:\n%s\nwant:\n%s", got, want)
	}
}

func TestPlanMemoryAliasesAndConsts(t *testing.T) {
	s := qi8.Shape{H: 2, W: 3, C: 2}
	flat := qi8.Shape{H: 1, W: 1, C: 12}
	cs := qi8.Shape{H: 1, W: 1, C: 12}
	g := &Graph{Layers: []Layer{
		pReshape(s, flat),    // 0 reshape of the graph input
		pRelu(flat),          // 1 relu of the reshape
		pConst(cs),           // 2 const
		pReshape(cs, s, 2),   // 3 reshape of the const (From explicit)
		pReshape(s, flat, 3), // 4 reshape of a reshape of a const
		pReshape(flat, s, 1), // 5 reshape of relu (alias of layer 1's tensor)
		pRelu(s),             // 6 relu of 5
		pConv(s, 4, 6),       // 7
		pConv(s, 5, 5),       // 8 reads 5 (alias)
		pAdd(flat, 1, 4),     // 9 add 1 and 4
	}}
	g.Layers[9] = pAdd(flat, 1, 4)
	if err := g.checkShapes(); err != nil {
		t.Fatal(err)
	}
	p := mustPlan(t, g)
	want := goldenAlias
	if got := planText(p); got != want {
		t.Fatalf("plan:\n%s\nwant:\n%s", got, want)
	}
}

func TestPlanMemoryFusedAndOutputs(t *testing.T) {
	s := qi8.Shape{H: 2, W: 2, C: 3}
	s6 := qi8.Shape{H: 2, W: 2, C: 6}
	s2 := qi8.Shape{H: 2, W: 2, C: 2}
	mk := func(outs []int) *Graph {
		return &Graph{Layers: []Layer{pRelu(s), pConv(s, 6), pRelu(s6), pConv(s6, 2), pRelu(s2)}, Outputs: outs}
	}
	const segs = "seg cpu 0+1\nseg b 1+2\nseg b 3+2\nscratch [{0 0} {0 0} {0 0} {0 0} {0 0}]\n"
	cases := []struct {
		outs []int
		want string // "" = ErrClaim
	}{
		{nil, segs + "out [{32 12} {0 0} {0 24} {0 0} {32 8}]\npersistent 0 activations 48 size 63\n"},
		{[]int{4}, segs + "out [{32 12} {0 0} {0 24} {0 0} {32 8}]\npersistent 0 activations 48 size 63\n"},
		{[]int{1, 4}, ""},
		{[]int{4, 4}, segs + "out [{32 12} {0 0} {0 24} {0 0} {32 8}]\npersistent 0 activations 48 size 63\n"},
		{[]int{3, 1}, ""},
		{[]int{0}, segs + "out [{32 12} {0 0} {0 24} {0 0} {48 8}]\npersistent 0 activations 64 size 79\n"},
	}
	for _, c := range cases {
		var log []string
		bk := &planFake{name: "b", claim: claimKinds(Conv2D, 2), log: &log}
		p, err := PlanMemory(mk(c.outs), bk)
		if c.want == "" {
			if err != ErrClaim {
				t.Errorf("outs %v: err %v, want ErrClaim", c.outs, err)
			}
			continue
		}
		if err != nil {
			t.Errorf("outs %v: %v", c.outs, err)
			continue
		}
		if got := planText(p); got != c.want {
			t.Errorf("outs %v:\n%s\nwant:\n%s", c.outs, got, c.want)
		}
		if strings.Join(log, " ") != "b:5:0 b:4:2 b:2:2" {
			t.Errorf("claims %v", log)
		}
	}
}

// randomGraph builds a valid DAG of n layers from seed.
func randomGraph(seed uint64) *Graph {
	r := rand.New(rand.NewPCG(seed, 77))
	n := 2 + r.IntN(14)
	sh := make([]qi8.Shape, 0, n)
	in := qi8.Shape{H: 1 + r.IntN(4), W: 1 + r.IntN(4), C: 1 + r.IntN(4)}
	var ls []Layer
	shape := func(p int) qi8.Shape {
		if p < 0 {
			return in
		}
		return sh[p]
	}
	for i := 0; i < n; i++ {
		var l Layer
		p := i - 1
		var from []int
		if i > 0 && r.IntN(3) == 0 {
			p = r.IntN(i+1) - 1
			from = []int{p}
		}
		src := shape(p)
		if i == 0 {
			src = in
		}
		switch k := r.IntN(8); {
		case k == 0 && i > 0:
			c := pConst(qi8.Shape{H: 1 + r.IntN(3), W: 1 + r.IntN(3), C: 1 + r.IntN(3)})
			l = c
		case k == 1:
			l = pReshape(src, qi8.Shape{H: 1, W: 1, C: src.Len()}, from...)
		case k == 2 || k == 3:
			l = pConv(src, 1+r.IntN(9), from...)
		case k == 4 && i > 1:
			// add with a partner of the same shape
			q := -2
			for c := r.IntN(i); c < i+i; c++ {
				if cand := c % i; sh[cand] == src && cand != p {
					q = cand
					break
				}
			}
			if q >= 0 && i > 0 {
				if p < 0 {
					p = 0
					src = sh[0]
					if sh[q] != src {
						l = pRelu(src, from...)
						break
					}
				}
				l = pAdd(src, p, q)
			} else {
				l = pRelu(src, from...)
			}
		default:
			l = pRelu(src, from...)
		}
		ls = append(ls, l)
		sh = append(sh, l.Out)
	}
	g := &Graph{Layers: ls}
	if r.IntN(3) == 0 {
		for k := 1 + r.IntN(3); k > 0; k-- {
			g.Outputs = append(g.Outputs, r.IntN(n))
		}
	}
	return g
}

func randomBackends(seed uint64, log *[]string) []Backend {
	r := rand.New(rand.NewPCG(seed, 99))
	var bs []Backend
	for k := r.IntN(3); k > 0; k-- {
		kind := []Kind{ReLU, Conv2D, Reshape, Add, Const}[r.IntN(5)]
		n := r.IntN(4)
		skip := r.IntN(3)
		bs = append(bs, &planFake{name: fmt.Sprintf("b%d", k), claim: func(ls []Layer) int {
			if ls[0].Kind == kind {
				return min(n, len(ls)+skip)
			}
			return 0
		}, log: log})
	}
	return bs
}

func TestPlanMemoryRandomCorpus(t *testing.T) {
	h := fnv.New64a()
	valid, withErr := 0, 0
	for seed := uint64(0); seed < 600; seed++ {
		g := randomGraph(seed)
		if err := g.checkShapes(); err != nil {
			continue
		}
		valid++
		var log []string
		p, err := PlanMemory(g, randomBackends(seed, &log)...)
		fmt.Fprintf(h, "seed %d err %v claims %v\n", seed, err, log)
		if err != nil {
			withErr++
			continue
		}
		fmt.Fprint(h, planText(p))
	}
	t.Logf("valid %d errors %d hash %016x", valid, withErr, h.Sum64())
	if valid < 500 || withErr == 0 || withErr > valid-100 {
		t.Fatalf("corpus not useful: valid %d errors %d", valid, withErr)
	}
	if got, want := fmt.Sprintf("%016x", h.Sum64()), goldenCorpus; got != want {
		t.Fatalf("corpus hash %s, want %s", got, want)
	}
}
