package compile

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

func resizeDump(g *qnet.Graph, h, w int) string {
	r, err := Resize(g, h, w)
	if err != nil {
		return "error: " + err.Error() + "\n"
	}
	var b strings.Builder
	for i, l := range r.Layers {
		fmt.Fprintf(&b, "  %d %v from %v in %v out %v k %dx%d axis %d\n", i, l.Kind, l.From, l.In, l.Out, l.KH, l.KW, l.Axis)
	}
	fmt.Fprintf(&b, "  outputs %v\n", r.Outputs)
	return b.String()
}

// TestResizeCharacterisation pins Resize at several sizes on the test graphs and on small graphs of each layer kind it
// handles or refuses (pad, global and plain pools, element-wise kinds, mean, add, mul, concat along each axis and a bad
// one, a concat reading forward, a size-dependent kind, reshapes), against testdata/resize.golden (set
// RESIZE_GOLDEN_UPDATE=1 to rewrite it after an intended change). The golden text includes the refusals' wording.
func TestResizeCharacterisation(t *testing.T) {
	s := qi8.Shape{H: 8, W: 8, C: 3}
	c4 := qi8.Shape{H: 8, W: 8, C: 4}
	conv := ruleConv(s, 4, 3)
	// conv1 reads the graph input, so that layers 0 and 1 are two branches
	conv1 := ruleConv(s, 4, 1)
	conv1.From = []int{-1}
	pool := func(kind qnet.Kind, in qi8.Shape, k, stride int, pad qi8.Padding) qnet.Layer {
		return qnet.Layer{Kind: kind, In: in, Out: qi8.Shape{H: in.H / stride, W: in.W / stride, C: in.C}, InQ: ruleQ, OutQ: ruleQ,
			KH: k, KW: k, StrideH: stride, StrideW: stride, Padding: pad, ActMin: -128, ActMax: 127}
	}
	concat := func(axis int, in, out qi8.Shape, from ...int) qnet.Layer {
		return qnet.Layer{Kind: qnet.Concat, From: from, Axis: axis, In: in, Out: out, InQ: ruleQ, OutQ: ruleQ}
	}
	layer := func(kind qnet.Kind, in, out qi8.Shape, from ...int) qnet.Layer {
		return qnet.Layer{Kind: kind, From: from, In: in, Out: out, InQ: ruleQ, OutQ: ruleQ}
	}
	raw := func(ls ...qnet.Layer) *qnet.Graph { return &qnet.Graph{Layers: ls} }
	valid := func(ls ...qnet.Layer) *qnet.Graph {
		g := raw(ls...)
		for i := range g.Layers {
			l := &g.Layers[i]
			nw, nb, nr := l.ParamCounts()
			l.Weights, l.Bias, l.Requant = make([]int8, nw), make([]int32, nb), make([]qi8.Requant, nr)
			if l.Kind == qnet.Add {
				rq, err := qi8.QuantizeAddMultipliers(0.5, 0.5)
				if err != nil {
					t.Fatal(err)
				}
				l.AddRQ = rq
			}
		}
		if err := qnet.SyntheticParams(g, 11); err != nil {
			t.Fatalf("synth %v: %v", ls[len(ls)-1].Kind, err)
		} else if i, err := g.Check(); err != nil {
			t.Fatalf("check %v layer %d: %v", ls[len(ls)-1].Kind, i, err)
		}
		return g
	}
	elem := func(kind qnet.Kind, in qi8.Shape, from ...int) qnet.Layer {
		l := layer(kind, in, in, from...)
		l.In2Q = ruleQ
		l.ActMin, l.ActMax = qi8.ActNone()
		return l
	}
	pad := layer(qnet.Pad, c4, qi8.Shape{H: 11, W: 12, C: 5})
	pad.Pads = [6]int{1, 2, 3, 1, 0, 1}
	cases := []struct {
		name string
		g    *qnet.Graph
	}{
		{"conv", valid(conv)},
		{"conv relu", valid(conv, ruleAct(qnet.ReLU, c4))},
		{"conv relu6 leaky", valid(conv, ruleAct(qnet.ReLU6, c4), ruleAct(qnet.LeakyReLU, c4))},
		{"pad", valid(conv, pad)},
		{"global max pool", valid(conv, pool(qnet.MaxPool2D, c4, 8, 8, qi8.PaddingValid))},
		{"global avg pool then conv", valid(conv, pool(qnet.AvgPool2D, c4, 8, 8, qi8.PaddingValid), ruleConv(qi8.Shape{H: 1, W: 1, C: 4}, 2, 1))},
		{"plain pools", valid(conv, pool(qnet.MaxPool2D, c4, 2, 2, qi8.PaddingValid), pool(qnet.AvgPool2D, qi8.Shape{H: 4, W: 4, C: 4}, 2, 2, qi8.PaddingSame))},
		{"mean", valid(conv, layer(qnet.Mean, c4, qi8.Shape{H: 1, W: 1, C: 4}))},
		{"add of two convs", valid(conv, conv1, elem(qnet.Add, c4, 1, 0))},
		{"concat axis 2", valid(conv, conv1, concat(2, c4, qi8.Shape{H: 8, W: 8, C: 8}, 0, 1))},
		{"concat axis 0", valid(conv, conv1, concat(0, c4, qi8.Shape{H: 16, W: 8, C: 4}, 0, 1))},
		{"concat axis 1 with the graph input", valid(ruleConv(s, 3, 1), concat(1, s, qi8.Shape{H: 8, W: 16, C: 3}, -1, 0))},
		{"concat bad axis", raw(conv, conv1, concat(3, c4, c4, 0, 1))},
		{"concat reads forward", raw(conv, conv1, concat(2, c4, c4, 0, 2))},
		{"fully connected", raw(conv, layer(qnet.FullyConnected, c4, qi8.Shape{H: 1, W: 1, C: 2}))},
		{"reshape to a column", valid(conv, layer(qnet.Reshape, c4, qi8.Shape{H: 64, W: 1, C: 4}))},
		{"reshape to a row", valid(conv, layer(qnet.Reshape, c4, qi8.Shape{H: 1, W: 64, C: 4}))},
		{"reshape to a square", valid(conv, layer(qnet.Reshape, c4, qi8.Shape{H: 8, W: 8, C: 4}))},
		{"fork 3", forkGraph(t, 3)},
		{"stride chain 8", strideChain(t, 8)},
		{"stride chain 16", strideChain(t, 16)},
		{"ssd heads 16x16", ssdHeads(t, 16, 16)},
		{"ssd heads 8x8", ssdHeads(t, 8, 8)},
		{"tail", tailGraph(t)},
	}
	var b strings.Builder
	for _, c := range cases {
		for _, hw := range [][2]int{{8, 8}, {16, 24}, {32, 32}, {5, 7}} {
			fmt.Fprintf(&b, "%s -> %dx%d:\n%s", c.name, hw[0], hw[1], resizeDump(c.g, hw[0], hw[1]))
		}
	}
	got := b.String()
	if os.Getenv("RESIZE_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/resize.golden", []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/resize.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(got, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("Resize differs from testdata/resize.golden:\n--- got ---\n%s--- want ---\n%s", got, want)
	}
}
