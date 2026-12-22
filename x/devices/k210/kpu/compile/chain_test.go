package compile

import (
	"slices"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// forkGraph is a feature map (layer 0, 16×16×4) read by a chain of mid
// 3×3 convs (layers 1…mid) and by a 1×1 head conv (layer mid+1), as a
// TFLite export orders them: the head last. Outputs: the end of the chain
// and the head.
func forkGraph(t *testing.T, mid int) *qnet.Graph {
	t.Helper()
	q := qnet.Quant{Scale: 0.05, ZP: -3}
	conv := func(from []int, in qi8.Shape, outC, k int) qnet.Layer {
		l := qnet.Layer{Kind: qnet.Conv2D, From: from, In: in, Out: qi8.Shape{C: outC}, InQ: q, OutQ: q,
			KH: k, KW: k, StrideH: 1, StrideW: 1, Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127}
		out, err := l.OutShape()
		if err != nil {
			t.Fatal(err)
		}
		l.Out = out
		return l
	}
	s := qi8.Shape{H: 16, W: 16, C: 4}
	g := &qnet.Graph{Layers: []qnet.Layer{conv(nil, s, 4, 3)}}
	for i := 1; i <= mid; i++ {
		var from []int
		if i == 1 {
			from = []int{0}
		}
		g.Layers = append(g.Layers, conv(from, s, 4, 3))
	}
	g.Layers = append(g.Layers, conv([]int{0}, s, 8, 1))
	g.Outputs = []int{mid, mid + 1}
	for i := range g.Layers {
		l := &g.Layers[i]
		nw, nb, nr := l.ParamCounts()
		l.Weights, l.Bias, l.Requant = make([]int8, nw), make([]int32, nb), make([]qi8.Requant, nr)
	}
	if err := qnet.SyntheticParams(g, 9); err != nil {
		t.Fatal(err)
	}
	if err := g.Validate(); err != nil {
		t.Fatal(err)
	}
	return g
}

// ownerOf returns the compiled segment that holds graph layer i.
func ownerOf(b *Backend, i int) *Segment {
	for _, s := range b.Segments() {
		if i >= s.First && i < s.First+s.Count {
			return s
		}
	}
	return nil
}

// convArgs returns the arguments of segment s's conv number i.
func convArgs(t *testing.T, s *Segment, i int) (kmodel.Conv, kmodel.Args) {
	t.Helper()
	c, err := s.Model.Layers[i].Conv()
	if err != nil {
		t.Fatal(err)
	}
	return c, s.Model.Args(c)
}

// lineRange is the KPU lines a tensor of the given shape takes from addr.
func lineRange(addr uint32, s qi8.Shape) (int, int) {
	return int(addr), int(addr) + lines(s)
}

// TestScheduleBranchesFirst: the head, which a TFLite export puts after the
// chain, runs right after the tensor it reads; the permutation says so, the
// graph computes what it did, and the input graph is not touched.
func TestScheduleBranchesFirst(t *testing.T) {
	g := forkGraph(t, 3)
	before := slices.Clone(g.Outputs)
	s, perm, err := Schedule(g)
	if err != nil {
		t.Fatal(err)
	}
	if want := []int{0, 4, 1, 2, 3}; !slices.Equal(perm, want) {
		t.Fatalf("order %v, want %v (layer 0, its head, then the chain)", perm, want)
	}
	if err := s.Validate(); err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(g.Outputs, before) || g.Layers[4].Out.C != 8 || g.Layers[1].From == nil {
		t.Error("Schedule changed its input graph")
	}
	in := randomInput(g.Layers[0].In.Len(), 3)
	ra, rb := newRunner(t, g), newRunner(t, s)
	if _, err := ra.Run(in); err != nil {
		t.Fatal(err)
	}
	if _, err := rb.Run(in); err != nil {
		t.Fatal(err)
	}
	for k := range 2 {
		if a, b := ra.Output(in, k), rb.Output(in, k); !slices.Equal(a, b) {
			t.Errorf("output %d differs after scheduling", k)
		}
	}
}

// TestScheduleLeavesChainsAlone: graphs in which no tensor has a reader that
// can run before the next layer of the chain keep their order.
func TestScheduleLeavesChainsAlone(t *testing.T) {
	for name, g := range map[string]*qnet.Graph{
		"mobilenet":    mobileNetPad(t, 0.25, 32),
		"stride chain": strideChain(t, 3),
	} {
		_, perm, err := Schedule(g)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		for k, p := range perm {
			if k != p {
				t.Fatalf("%s: layer %d moved to %d", name, p, k)
			}
		}
	}
}

// TestHeadsReadBackboneInPlace: with the head scheduled after its producer,
// the chain and the head both read the feature map where the first conv left
// it. Only the graph's input is uploaded; nothing but the two graph outputs
// is read back; the head's output stays clear of the feature map while the
// chain still has to read it.
func TestHeadsReadBackboneInPlace(t *testing.T) {
	g, _, err := Schedule(forkGraph(t, 3))
	if err != nil {
		t.Fatal(err)
	}
	be, err := CompileChained(g, kpu.SharedEmulated())
	if err != nil {
		t.Fatal(err)
	}
	prod, head, chain := ownerOf(be, 0), ownerOf(be, 1), ownerOf(be, 2)
	if prod == nil || head == nil || chain == nil || len(be.Segments()) != 3 {
		t.Fatalf("segments: %d, want the producer, the head and the chain", len(be.Segments()))
	}
	if prod.Resident || !prod.Kept || !head.Resident || head.Kept || !chain.Resident || chain.Kept {
		t.Fatalf("resident/kept: producer %v/%v, head %v/%v, chain %v/%v; want false/true, true/false, true/false",
			prod.Resident, prod.Kept, head.Resident, head.Kept, chain.Resident, chain.Kept)
	}
	last := len(prod.Model.Layers) - 1
	pc, pa := convArgs(t, prod, last)
	if pc.Flags&kmodel.FlagMainMemOut != 0 || len(prod.Model.Outputs) != 0 {
		t.Errorf("the producer reads its output back (flags %d, %d outputs)", pc.Flags, len(prod.Model.Outputs))
	}
	tin := g.Layers[0].Out
	t0, t1 := lineRange(pa.DstAddr(), tin)
	for name, s := range map[string]*Segment{"head": head, "chain": chain} {
		c, a := convArgs(t, s, 0)
		if c.Flags&kmodel.FlagResidentIn == 0 || !s.Runner.Resident() {
			t.Errorf("%s: first conv flags %d, runner resident %v", name, c.Flags, s.Runner.Resident())
		}
		if a.SrcAddr() != pa.DstAddr() {
			t.Errorf("%s reads line %d, the producer wrote line %d", name, a.SrcAddr(), pa.DstAddr())
		}
	}
	// The head runs while the chain still has to read the map.
	_, ha := convArgs(t, head, 0)
	if h0, h1 := lineRange(ha.DstAddr(), g.Layers[1].Out); h0 < t1 && t0 < h1 {
		t.Errorf("the head writes lines [%d,%d), over the feature map [%d,%d) the chain reads next", h0, h1, t0, t1)
	}
	var up, back int
	for _, s := range be.Segments() {
		if !s.Resident {
			up += s.in.Len()
		}
		if !s.Kept {
			back += s.out.Len()
		}
	}
	if want := g.Layers[0].In.Len(); up != want {
		t.Errorf("uploaded %d B, want %d (the graph input only)", up, want)
	}
	if want := g.Layers[3].Out.Len() + g.Layers[1].Out.Len(); back != want {
		t.Errorf("read back %d B, want %d (the two graph outputs only)", back, want)
	}
}

// TestChainFallsBackWhenTheMapIsOverwritten: left in its exported order, the
// chain runs before the head and its second conv writes over the feature map
// the head still has to read. The tensors then go through main memory, as
// they did before chaining.
func TestChainFallsBackWhenTheMapIsOverwritten(t *testing.T) {
	g := forkGraph(t, 3)
	be, err := CompileChained(g, kpu.SharedEmulated())
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range be.Segments() {
		if s.Resident || s.Kept {
			t.Errorf("segment at layer %d: resident %v, kept %v; want neither", s.First, s.Resident, s.Kept)
		}
	}
}

// TestChainedOutputsEqualUnchained: scheduled and chained, the graphs give
// exactly the outputs of the same graphs compiled with every tensor going
// through main memory.
func TestChainedOutputsEqualUnchained(t *testing.T) {
	for name, g := range map[string]*qnet.Graph{"fork": forkGraph(t, 3), "ssd heads": ssdHeads(t, 16, 16)} {
		ref, err := Compile(g, kpu.NewEmulated)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		sg, _, err := Schedule(g)
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		got, err := CompileChained(sg, kpu.SharedEmulated())
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		var resident int
		for _, s := range got.Segments() {
			if s.Resident {
				resident++
			}
		}
		if resident == 0 {
			t.Fatalf("%s: no segment reads its input in place", name)
		}
		rr, rg := newRunner(t, g, ref), newRunner(t, sg, got)
		for seed := range uint64(4) {
			in := randomInput(g.Layers[0].In.Len(), seed+1)
			if _, err := rr.Run(in); err != nil {
				t.Fatal(err)
			}
			if _, err := rg.Run(in); err != nil {
				t.Fatal(err)
			}
			for k := range g.NumOutputs() {
				if a, b := rr.Output(in, k), rg.Output(in, k); !slices.Equal(a, b) {
					t.Fatalf("%s, input %d: output %d differs from the unchained graph's", name, seed, k)
				}
			}
		}
	}
}
