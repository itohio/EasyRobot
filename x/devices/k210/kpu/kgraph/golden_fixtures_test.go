package kgraph_test

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// The fixtures of the golden: synthetic graphs, their segments (random bytes, since the file only carries a kmodel) and extras. They are written with
// Encode, so that the golden holds what Encode writes and Parse reads; no model file of the repository is needed, and the fixtures need no compiler.

// xorshift is a xorshift32 stream of bytes and numbers, the same on every machine.
type xorshift uint32

func (r *xorshift) next() uint32 {
	x := uint32(*r)
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	*r = xorshift(x)
	return x
}

// blob returns n bytes from the stream seeded with seed.
func blob(seed uint32, n int) []byte {
	r := xorshift(seed*2654435761 + 1)
	b := make([]byte, n)
	for i := range b {
		b[i] = byte(r.next() >> 11)
	}
	return b
}

// goldenFixture is a graph with its bound parameters, the segments that carry kmodels and the extras of a file.
type goldenFixture struct {
	name   string
	graph  *qnet.Graph
	segs   []kgraph.Segment
	extras []kgraph.Extra
}

// check validates a graph the fixture builds and binds synthetic parameters to its layers.
func bind(t *testing.T, g *qnet.Graph, seed uint64) *qnet.Graph {
	t.Helper()
	for i := range g.Layers {
		l := &g.Layers[i]
		nw, nb, nr := l.ParamCounts()
		l.Weights, l.Bias, l.Requant = make([]int8, nw), make([]int32, nb), make([]qi8.Requant, nr)
	}
	if err := qnet.SyntheticParams(g, seed); err != nil {
		t.Fatal(err)
	}
	if i, err := g.Check(); err != nil {
		t.Fatalf("fixture graph: layer %d: %v", i, err)
	}
	return g
}

// sink is a graph with every layer kind the format holds: a valid convolution and a same-padded depthwise one, both pools (the average with ties up),
// both ReLUs, a Pad with a value, a Reshape, a Logistic and a Concat of the Reshape and the Logistic through a Rescale map with a hole.
func sink(t *testing.T) *qnet.Graph {
	t.Helper()
	q := qnet.Quant{Scale: 0.05, ZP: -3}
	sh := func(h, w, c int) qi8.Shape { return qi8.Shape{H: h, W: w, C: c} }
	conv := func(l qnet.Layer) qnet.Layer {
		out, err := l.OutShape()
		if err != nil {
			t.Fatalf("%v layer %+v: %v", l.Kind, l.In, err)
		}
		l.Out = out
		return l
	}
	lp, err := qi8.QuantizeLogistic(q.Scale, q.ZP)
	if err != nil {
		t.Fatal(err)
	}
	rescale, err := qi8.QuantizeConcatRescale(qnet.LogisticOutQuant.Scale, qnet.LogisticOutQuant.ZP, q.Scale, q.ZP)
	if err != nil {
		t.Fatal(err)
	}
	g := &qnet.Graph{Layers: []qnet.Layer{
		conv(qnet.Layer{Kind: qnet.Conv2D, In: sh(8, 8, 3), Out: sh(0, 0, 4), InQ: q, OutQ: q, KH: 3, KW: 3, StrideH: 1, StrideW: 1,
			Padding: qi8.PaddingValid, ActMin: -100, ActMax: 120, WZP: 2, Round: qi8.RoundTFLite}), // 0: 6x6x4
		conv(qnet.Layer{Kind: qnet.DepthwiseConv2D, In: sh(6, 6, 4), InQ: q, OutQ: q, KH: 3, KW: 3, StrideH: 1, StrideW: 1,
			Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127}), // 1: 6x6x4
		conv(qnet.Layer{Kind: qnet.MaxPool2D, In: sh(6, 6, 4), InQ: q, OutQ: q, KH: 2, KW: 2, StrideH: 2, StrideW: 2, Padding: qi8.PaddingValid}),              // 2: 3x3x4
		conv(qnet.Layer{Kind: qnet.AvgPool2D, In: sh(3, 3, 4), InQ: q, OutQ: q, KH: 3, KW: 3, StrideH: 1, StrideW: 1, Padding: qi8.PaddingSame, TiesUp: true}), // 3
		{Kind: qnet.ReLU, In: sh(3, 3, 4), Out: sh(3, 3, 4), InQ: q, OutQ: q},                                                                                  // 4
		{Kind: qnet.ReLU6, In: sh(3, 3, 4), Out: sh(3, 3, 4), InQ: q, OutQ: q},                                                                                 // 5
		conv(qnet.Layer{Kind: qnet.Pad, In: sh(3, 3, 4), InQ: q, OutQ: q, Pads: [6]int{1, 0, 0, 2, 0, 0}, PadValue: -5}),                                       // 6: 4x5x4
		{Kind: qnet.Reshape, In: sh(4, 5, 4), Out: sh(1, 20, 4), InQ: q, OutQ: q},                                                                              // 7
		{Kind: qnet.Logistic, In: sh(1, 20, 4), Out: sh(1, 20, 4), InQ: q, OutQ: qnet.LogisticOutQuant, LogisticParams: &lp},                                   // 8
		{Kind: qnet.Concat, From: []int{7, 8}, Axis: 2, In: sh(1, 20, 4), Out: sh(1, 20, 8), InQ: q, OutQ: q, Rescale: []*[256]int8{nil, rescale}},             // 9
	}}
	g.Layers[8].From = []int{7}
	return bind(t, g, 5)
}

// tiny is a single 1x1 convolution over one pixel and one channel: one weight, one bias, one requant entry, so that the blocks of a file are of odd sizes.
func tiny(t *testing.T) *qnet.Graph {
	t.Helper()
	q := qnet.Quant{Scale: 0.1, ZP: 0}
	l := qnet.Layer{Kind: qnet.Conv2D, In: qi8.Shape{H: 1, W: 1, C: 1}, Out: qi8.Shape{C: 1}, InQ: q, OutQ: q, KH: 1, KW: 1, StrideH: 1, StrideW: 1,
		Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127}
	out, err := l.OutShape()
	if err != nil {
		t.Fatal(err)
	}
	l.Out = out
	return bind(t, &qnet.Graph{Layers: []qnet.Layer{l}}, 3)
}

// threeWay concatenates three feature maps along each axis, with every input quantised as the output and no Rescale.
func threeWay(t *testing.T, axis int) *qnet.Graph {
	t.Helper()
	q := qnet.Quant{Scale: 0.05, ZP: 4}
	in := qi8.Shape{H: 4, W: 4, C: 2}
	mk := func(from []int) qnet.Layer {
		l := qnet.Layer{Kind: qnet.Conv2D, From: from, In: in, InQ: q, OutQ: q, KH: 1, KW: 1, StrideH: 1, StrideW: 1, Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127}
		l.Out = qi8.Shape{H: 4, W: 4, C: 2}
		return l
	}
	out := in
	switch axis {
	case 0:
		out.H *= 3
	case 1:
		out.W *= 3
	default:
		out.C *= 3
	}
	g := &qnet.Graph{Layers: []qnet.Layer{
		mk([]int{-1}), mk([]int{-1}), mk([]int{-1}),
		{Kind: qnet.Concat, From: []int{0, 1, 2}, Axis: axis, In: in, Out: out, InQ: q, OutQ: q},
	}}
	return bind(t, g, 11)
}

// goldenFixtures returns every fixture of the golden, in a fixed order.
func goldenFixtures(t *testing.T) []goldenFixture {
	t.Helper()
	var fx []goldenFixture
	add := func(name string, g *qnet.Graph, segs []kgraph.Segment, extras ...kgraph.Extra) {
		fx = append(fx, goldenFixture{name: name, graph: g, segs: segs, extras: extras})
	}
	seg := func(first, count, n int) kgraph.Segment {
		return kgraph.Segment{First: first, Count: count, Kmodel: blob(uint32(first*31+count*7+n), n)}
	}

	add("sink_plain", sink(t), nil)
	add("sink_one_segment", sink(t), []kgraph.Segment{seg(0, 2, 300)})
	add("sink_segments_adjacent", sink(t), []kgraph.Segment{seg(0, 1, 128), seg(1, 1, 129), seg(2, 2, 127)})
	add("sink_segments_apart", sink(t), []kgraph.Segment{seg(1, 1, 1), seg(4, 3, 1000), seg(9, 1, 256)})
	add("sink_segment_last_layer", sink(t), []kgraph.Segment{seg(9, 1, 17)})
	add("sink_whole_graph_one_segment", sink(t), []kgraph.Segment{seg(0, 10, 5000)})
	add("sink_extras", sink(t), []kgraph.Segment{seg(0, 2, 300)},
		kgraph.Extra{Tag: "a", Data: blob(1, 3)}, kgraph.Extra{Tag: "eightchr", Data: blob(2, 16)}, kgraph.Extra{Tag: "empty", Data: nil},
		kgraph.Extra{Tag: "anchors", Data: kgraph.Float32s([]float32{0.5, -1, 3e9, 1e-7})}, kgraph.Extra{Tag: "odd", Data: blob(3, 17)})
	add("sink_extra_empty_last", sink(t), nil, kgraph.Extra{Tag: "a", Data: blob(6, 40)}, kgraph.Extra{Tag: "last", Data: nil})
	add("sink_extras_only", sink(t), nil, kgraph.Extra{Tag: "x", Data: blob(4, 1)})
	var many []kgraph.Extra
	for i := 0; i < 20; i++ {
		many = append(many, kgraph.Extra{Tag: fmt.Sprintf("e%d", i), Data: blob(uint32(10+i), i*5)})
	}
	add("sink_twenty_extras", sink(t), []kgraph.Segment{seg(0, 3, 200)}, many...)
	g := sink(t)
	g.Outputs = []int{9, 8, 3}
	add("sink_three_outputs", g, []kgraph.Segment{seg(0, 2, 300)})
	g = sink(t)
	g.Outputs = []int{0}
	add("sink_output_first_layer", g, nil)
	g = sink(t)
	g.Layers[9].From = []int{7, 7}
	g.Layers[9].Rescale = nil
	add("sink_concat_without_rescale_maps", bind(t, g, 5), nil)
	g = sink(t)
	g.Layers[9].From = []int{7, 7}
	g.Layers[9].Rescale = []*[256]int8{nil, nil}
	add("sink_concat_all_maps_nil", bind(t, g, 5), nil)
	g = sink(t)
	g.Layers[9].From = []int{8, 7}
	g.Layers[9].InQ = qnet.LogisticOutQuant
	g.Layers[9].Rescale = []*[256]int8{g.Layers[9].Rescale[1], nil}
	add("sink_concat_hole_second", bind(t, g, 5), nil)
	g = sink(t)
	g.Outputs = []int{9, 8, 3}
	add("sink_all_tables", g, []kgraph.Segment{seg(0, 1, 200), seg(2, 2, 129)},
		kgraph.Extra{Tag: "anchors", Data: kgraph.Float32s([]float32{0.5, -1})}, kgraph.Extra{Tag: "n", Data: blob(8, 5)}, kgraph.Extra{Tag: "z", Data: blob(9, 33)})
	add("tiny", tiny(t), nil)
	add("tiny_segment", tiny(t), []kgraph.Segment{seg(0, 1, 640)}, kgraph.Extra{Tag: "t", Data: []byte{1}})
	for axis := 0; axis < 3; axis++ {
		add(fmt.Sprintf("concat3_axis%d", axis), threeWay(t, axis), nil)
		add(fmt.Sprintf("concat3_axis%d_segments", axis), threeWay(t, axis), []kgraph.Segment{seg(0, 3, 128)})
	}
	add("detector", detector(t), []kgraph.Segment{seg(0, 2, 4096), seg(2, 2, 3000), seg(6, 1, 129)}, kgraph.Extra{Tag: "anchors", Data: kgraph.Float32s([]float32{0.1, 0.2, 0.3, 0.4})})
	add("detector_plain", detector(t), nil)
	add("fork", fork(t), []kgraph.Segment{seg(1, 3, 777)})
	add("fork_plain", fork(t), nil)
	return fx
}
