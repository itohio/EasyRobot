package compile

import (
	"testing"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kmodel"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

var widenQ = qnet.Quant{Scale: 0.05, ZP: -3}

func widenConv(t *testing.T, from []int, in qi8.Shape, outC, k, stride int, pad qi8.Padding) qnet.Layer {
	t.Helper()
	l := qnet.Layer{Kind: qnet.Conv2D, From: from, In: in, Out: qi8.Shape{C: outC}, InQ: widenQ, OutQ: widenQ,
		KH: k, KW: k, StrideH: stride, StrideW: stride, Padding: pad, ActMin: -128, ActMax: 127}
	out, err := l.OutShape()
	if err != nil {
		t.Fatal(err)
	}
	l.Out = out
	return l
}

func widenPad(from []int, in qi8.Shape) qnet.Layer {
	return qnet.Layer{Kind: qnet.Pad, From: from, In: in, Out: qi8.Shape{H: in.H + 2, W: in.W + 2, C: in.C},
		InQ: widenQ, OutQ: widenQ, Pads: [6]int{1, 1, 1, 1, 0, 0}, PadValue: widenQ.ZP}
}

func widenFinish(t *testing.T, g *qnet.Graph, seed uint64) *qnet.Graph {
	t.Helper()
	for i := range g.Layers {
		l := &g.Layers[i]
		nw, nb, nr := l.ParamCounts()
		l.Weights, l.Bias, l.Requant = make([]int8, nw), make([]int32, nb), make([]qi8.Requant, nr)
	}
	if err := qnet.SyntheticParams(g, seed); err != nil {
		t.Fatal(err)
	}
	if err := g.Validate(); err != nil {
		t.Fatal(err)
	}
	return g
}

// tailGraph is the tail of an SSD detector's extra layers: a stride-2 conv
// to 2×2 (its input is 4×4), 1×1 heads and a reduce conv on the 2×2 map, a
// padded stride-2 conv from 2×2 to 1×1, heads and a reduce conv on the 1×1
// map, and a padded stride-2 conv from 1×1 to 1×1. Layers 2, 3, 7 and 11
// are heads (the outputs).
func tailGraph(t *testing.T) *qnet.Graph {
	t.Helper()
	s := func(h, w, c int) qi8.Shape { return qi8.Shape{H: h, W: w, C: c} }
	g := &qnet.Graph{Layers: []qnet.Layer{
		widenPad(nil, s(4, 4, 8)),                                      // 0
		widenConv(t, nil, s(6, 6, 8), 16, 3, 2, qi8.PaddingValid),      // 1: 4×4 → 2×2
		widenConv(t, []int{1}, s(2, 2, 16), 8, 1, 1, qi8.PaddingSame),  // 2 head
		widenConv(t, []int{1}, s(2, 2, 16), 12, 1, 1, qi8.PaddingSame), // 3 head
		widenConv(t, []int{1}, s(2, 2, 16), 16, 1, 1, qi8.PaddingSame), // 4 reduce
		widenPad([]int{4}, s(2, 2, 16)),                                // 5
		widenConv(t, nil, s(4, 4, 16), 16, 3, 2, qi8.PaddingValid),     // 6: 2×2 → 1×1
		widenConv(t, []int{6}, s(1, 1, 16), 6, 1, 1, qi8.PaddingSame),  // 7 head
		widenConv(t, []int{6}, s(1, 1, 16), 16, 1, 1, qi8.PaddingSame), // 8 reduce
		widenPad([]int{8}, s(1, 1, 16)),                                // 9
		widenConv(t, nil, s(3, 3, 16), 16, 3, 2, qi8.PaddingValid),     // 10: 1×1 → 1×1
		widenConv(t, []int{10}, s(1, 1, 16), 4, 1, 1, qi8.PaddingSame), // 11 head
	}, Outputs: []int{2, 3, 7, 11}}
	return widenFinish(t, g, 5)
}

// onKPU reports which graph layers a compiled backend runs.
func onKPU(b *Backend) map[int]*Segment {
	m := map[int]*Segment{}
	for _, s := range b.Segments() {
		for i := s.First; i < s.First+s.Count; i++ {
			m[i] = s
		}
	}
	return m
}

// convDepth is the number of convolutions on the longest path to layer i.
func convDepth(g *qnet.Graph, i int) int {
	l := &g.Layers[i]
	from := l.From
	if from == nil && i > 0 {
		from = []int{i - 1}
	}
	d := 0
	for _, p := range from {
		d = max(d, convDepth(g, p))
	}
	if l.Kind == qnet.Conv2D || l.Kind == qnet.DepthwiseConv2D {
		d++
	}
	return d
}

// TestWidenedTailRunsOnKPU: with Widen the convolutions on maps smaller
// than 4×4 run on the KPU, each as a segment of its own that is uploaded
// and read back (never chained), and the outputs stay within a LSB per
// convolution of the CPU's. Without it they stay on the CPU, as before.
func TestWidenedTailRunsOnKPU(t *testing.T) {
	g := tailGraph(t)
	def, err := Compile(g, kpu.NewEmulated)
	if err != nil {
		t.Fatal(err)
	}
	if n := len(onKPU(def)); n != 0 {
		t.Errorf("default Compile puts %d tail layers on the KPU, want 0 (every map in it has a side under 4 or comes from one)", n)
	}
	be, err := CompileWith(g, kpu.NewEmulated, Options{Chain: true, Widen: true})
	if err != nil {
		t.Fatal(err)
	}
	on := onKPU(be)
	for i, l := range g.Layers {
		if l.Kind == qnet.Conv2D && on[i] == nil {
			t.Errorf("conv layer %d (%v → %v) is on the CPU", i, l.In, l.Out)
		}
	}
	for _, i := range []int{2, 3, 4, 7, 8, 11} {
		s := on[i]
		if s == nil {
			continue
		}
		if !s.Widened || s.Resident || s.Kept || len(s.Groups) != 1 {
			t.Errorf("layer %d: widened %v resident %v kept %v, %d groups; want true false false 1", i, s.Widened, s.Resident, s.Kept, len(s.Groups))
		}
	}
	if s := on[1]; s != nil && (s.Widened || s.Kept) {
		t.Errorf("layer 1 (a 4×4 input, 2×2 output): widened %v kept %v, want neither", s.Widened, s.Kept)
	}
	in := randomInput(g.Layers[0].In.Len(), 3)
	rk, rc := newRunner(t, g, be), newRunner(t, g)
	if _, err := rk.Run(in); err != nil {
		t.Fatal(err)
	}
	if _, err := rc.Run(in); err != nil {
		t.Fatal(err)
	}
	for k, o := range g.Outputs {
		a, b := rk.Output(in, k), rc.Output(in, k)
		tol := convDepth(g, o)
		for i := range a {
			if d := int(a[i]) - int(b[i]); d > tol || d < -tol {
				t.Errorf("output %d (layer %d) value %d: KPU %d, CPU %d, more than %d LSB apart", k, o, i, a[i], b[i], tol)
				break
			}
		}
	}
}

// TestWidenedEqualsTheSmallMap: a layer run widened (uploaded MinSide
// wide, padded with the input's zero point, cropped) gives, on the emulated
// KPU, the very bytes the layer gives on the small map itself, where the
// emulator can run it, and stays within a LSB of the CPU everywhere.
func TestWidenedEqualsTheSmallMap(t *testing.T) {
	type tc struct {
		name  string
		in    qi8.Shape
		k, s  int
		oc    int
		exact bool // the small map lowers as it is (even stride-2 input)
	}
	for _, c := range []tc{
		{"1×1 conv on 1×1", qi8.Shape{H: 1, W: 1, C: 12}, 1, 1, 7, true},
		{"1×1 conv on 2×2", qi8.Shape{H: 2, W: 2, C: 16}, 1, 1, 24, true},
		{"1×1 conv on 3×2", qi8.Shape{H: 3, W: 2, C: 9}, 1, 1, 5, true},
		{"3×3 SAME conv on 2×2", qi8.Shape{H: 2, W: 2, C: 8}, 3, 1, 6, true},
		{"3×3 SAME conv on 1×3", qi8.Shape{H: 1, W: 3, C: 4}, 3, 1, 8, true},
		{"padded 3×3 stride 2 on 2×2", qi8.Shape{H: 2, W: 2, C: 16}, 3, 2, 12, true},
		{"padded 3×3 stride 2 on 1×1", qi8.Shape{H: 1, W: 1, C: 8}, 3, 2, 10, false},
		{"padded 3×3 stride 2 on 3×3", qi8.Shape{H: 3, W: 3, C: 8}, 3, 2, 10, false},
	} {
		var g *qnet.Graph
		conv := widenConv(t, nil, c.in, c.oc, c.k, c.s, qi8.PaddingSame)
		var padL *qnet.Layer
		if c.s == 2 {
			p := widenPad(nil, c.in)
			padL = &p
			conv = widenConv(t, nil, p.Out, c.oc, 3, 2, qi8.PaddingValid)
			g = widenFinish(t, &qnet.Graph{Layers: []qnet.Layer{p, conv}}, 11)
		} else {
			g = widenFinish(t, &qnet.Graph{Layers: []qnet.Layer{conv}}, 11)
		}
		be, err := CompileWith(g, kpu.NewEmulated, Options{Widen: true})
		if err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		if len(be.Segments()) != 1 || !be.Segments()[0].Widened || be.Segments()[0].Count != len(g.Layers) {
			t.Fatalf("%s: %d segments, want one widened segment over all %d layers", c.name, len(be.Segments()), len(g.Layers))
		}
		in := randomInput(g.Layers[0].In.Len(), 21)
		rk, rc := newRunner(t, g, be), newRunner(t, g)
		if _, err := rk.Run(in); err != nil {
			t.Fatal(err)
		}
		if _, err := rc.Run(in); err != nil {
			t.Fatal(err)
		}
		got, cpu := rk.Output(in, 0), rc.Output(in, 0)
		for i := range got {
			if d := int(got[i]) - int(cpu[i]); d > 1 || d < -1 {
				t.Errorf("%s: value %d: widened KPU %d, CPU %d", c.name, i, got[i], cpu[i])
				break
			}
		}
		if !c.exact {
			continue
		}
		// The small map itself, on the emulated KPU.
		lf := Fuse{Pad: padL}
		src := uint32(ramLines - lines(c.in))
		cv, err := Lower(&g.Layers[len(g.Layers)-1], lf, src, 0)
		if err != nil {
			t.Fatalf("%s: the small map does not lower: %v", c.name, err)
		}
		out := g.Layers[len(g.Layers)-1].Out
		b := kmodel.NewBuilder(true, 0)
		b.SetMainMem(uint32(out.Len()))
		b.AddOutput(kmodel.Output{Size: uint32(out.Len())})
		b.AddConvToMain(0, cv.Args, cv.Weights, cv.BN, cv.Act)
		data, err := b.Build()
		if err != nil {
			t.Fatal(err)
		}
		m, err := kmodel.Parse(kpu.AlignedCopy(data))
		if err != nil {
			t.Fatal(err)
		}
		r, err := kpu.NewEmulated(m, make([]byte, m.MainMemUsage))
		if err != nil {
			t.Fatal(err)
		}
		chw := make([]byte, c.in.Len())
		kgraph.ToCHW(chw, in, c.in.H*c.in.W, c.in.C)
		if err := r.Run(chw); err != nil {
			t.Fatal(err)
		}
		want := make([]int8, out.Len())
		kgraph.FromCHW(want, r.Output(0), out.H*out.W, out.C)
		for i := range got {
			if got[i] != want[i] {
				t.Errorf("%s: value %d: widened %d, the small map %d", c.name, i, got[i], want[i])
				break
			}
		}
	}
}
