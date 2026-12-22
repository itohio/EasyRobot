package kgraph_test

import (
	"math/rand/v2"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/k210/kpu"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/compile"
	"github.com/itohio/EasyRobot/x/devices/k210/kpu/kgraph"
	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// TestWideConversions: ToCHWWide puts a w×h image at the top left of kw×kh
// planes filled with pad, and FromCHWCrop takes it back, for several shapes.
func TestWideConversions(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for _, c := range []struct{ w, h, ch, kw, kh int }{{1, 1, 5, 4, 4}, {2, 2, 3, 4, 4}, {3, 2, 7, 4, 4}, {1, 3, 2, 4, 4}, {4, 4, 3, 4, 4}} {
		src := make([]int8, c.w*c.h*c.ch)
		for i := range src {
			src[i] = int8(r.IntN(256) - 128)
		}
		const pad = 0xA5
		chw := make([]byte, c.kw*c.kh*c.ch)
		for i := range chw {
			chw[i] = 0x11 // stale: must all be overwritten
		}
		kgraph.ToCHWWide(chw, src, c.w, c.h, c.ch, c.kw, c.kh, pad)
		for ch := range c.ch {
			for y := range c.kh {
				for x := range c.kw {
					got := chw[ch*c.kw*c.kh+y*c.kw+x]
					want := byte(pad)
					if x < c.w && y < c.h {
						want = byte(src[(y*c.w+x)*c.ch+ch]) ^ 0x80
					}
					if got != want {
						t.Fatalf("%+v: plane %d (%d,%d): %#x, want %#x", c, ch, y, x, got, want)
					}
				}
			}
		}
		back := make([]int8, len(src))
		kgraph.FromCHWCrop(back, chw, c.w, c.h, c.ch, c.kw, c.kh)
		for i := range src {
			if back[i] != src[i] {
				t.Fatalf("%+v: value %d: %d after the round trip, want %d", c, i, back[i], src[i])
			}
		}
	}
}

func wideQ() qnet.Quant { return qnet.Quant{Scale: 0.05, ZP: -3} }

func wideConv(t *testing.T, in qi8.Shape, outC, k, stride int, pad qi8.Padding) qnet.Layer {
	t.Helper()
	q := wideQ()
	l := qnet.Layer{Kind: qnet.Conv2D, In: in, Out: qi8.Shape{C: outC}, InQ: q, OutQ: q,
		KH: k, KW: k, StrideH: stride, StrideW: stride, Padding: pad, ActMin: -128, ActMax: 127}
	out, err := l.OutShape()
	if err != nil {
		t.Fatal(err)
	}
	l.Out = out
	return l
}

// TestWidenedRunFromFile: a graph whose KPU layers all have maps smaller
// than 4×4 (a padded stride-2 conv from 2×2, then a 1×1 conv) runs from its
// file as the compiled graph does, byte for byte; the upload buffer is the
// widened input (4×4×8), and a Run allocates nothing.
func TestWidenedRunFromFile(t *testing.T) {
	q := wideQ()
	in := qi8.Shape{H: 2, W: 2, C: 8}
	pad := qnet.Layer{Kind: qnet.Pad, In: in, Out: qi8.Shape{H: 4, W: 4, C: 8}, InQ: q, OutQ: q, Pads: [6]int{1, 1, 1, 1, 0, 0}, PadValue: q.ZP}
	c1 := wideConv(t, pad.Out, 8, 3, 2, qi8.PaddingValid)
	c2 := wideConv(t, c1.Out, 6, 1, 1, qi8.PaddingSame)
	g := &qnet.Graph{Layers: []qnet.Layer{pad, c1, c2}}
	for i := range g.Layers {
		l := &g.Layers[i]
		nw, nb, nr := l.ParamCounts()
		l.Weights, l.Bias, l.Requant = make([]int8, nw), make([]int32, nb), make([]qi8.Requant, nr)
	}
	if err := qnet.SyntheticParams(g, 4); err != nil {
		t.Fatal(err)
	}
	if err := g.Validate(); err != nil {
		t.Fatal(err)
	}
	be, err := compile.CompileWith(g, kpu.NewEmulated, compile.Options{Widen: true})
	if err != nil {
		t.Fatal(err)
	}
	if len(be.Segments()) != 2 {
		t.Fatalf("%d segments, want 2 (the padded conv and the 1×1 conv)", len(be.Segments()))
	}
	data, err := be.File(g)
	if err != nil {
		t.Fatal(err)
	}
	f, err := kgraph.Parse(kpu.AlignedCopy(data))
	if err != nil {
		t.Fatal(err)
	}
	fb, err := kgraph.NewBackend(f, kpu.NewEmulated)
	if err != nil {
		t.Fatal(err)
	}
	x := input(in.Len())
	ro, rf := runner(t, g, be), runner(t, &f.Graph, fb)
	if _, err := ro.Run(x); err != nil {
		t.Fatal(err)
	}
	if _, err := rf.Run(x); err != nil {
		t.Fatal(err)
	}
	if string(i8b(rf.Output(x, 0))) != string(i8b(ro.Output(x, 0))) {
		t.Errorf("the file's output differs from the compiled graph's")
	}
	if up, _ := fb.BufferBytes(); up != 4*4*8 {
		t.Errorf("upload buffer %d B, want %d (the widened 4×4×8 input)", up, 4*4*8)
	}
	if n := testing.AllocsPerRun(5, func() {
		if _, err := rf.Run(x); err != nil {
			t.Fatal(err)
		}
	}); n != 0 {
		t.Errorf("Run allocates %v times", n)
	}
}
