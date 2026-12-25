package tfl

import (
	"errors"
	"slices"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/qnet"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

func TestConvLayerFields(t *testing.T) {
	b := newMB()
	in := b.act([]int32{1, 6, 5, 3}, 1.0/128, -1)
	scales := []float32{0.01, 0.02, 0.004, 0.03}
	w, wd := b.weights([]int32{4, 3, 3, 3}, scales, 0)
	bi, bv := b.bias(4)
	out := b.act([]int32{1, 2, 3, 4}, 0.05, -128)
	b.op(opConv2D, []int32{in, w, bi}, []int32{out}, optConv2D, optsConv2D(padSame, 2, 3, actRelu6, 1, 1))
	b.io([]int32{in}, []int32{out})
	g, err := Load(b.bytes())
	if err != nil {
		t.Fatal(err)
	}
	if len(g.Layers) != 1 {
		t.Fatalf("%d layers, want 1", len(g.Layers))
	}
	l := g.Layers[0]

	if l.Kind != qnet.Conv2D || l.KH != 3 || l.KW != 3 || l.StrideW != 2 || l.StrideH != 3 || l.Padding != qi8.PaddingSame {
		t.Errorf("kind %v kernel %dx%d stride w%d h%d padding %v", l.Kind, l.KH, l.KW, l.StrideW, l.StrideH, l.Padding)
	}
	if l.In != (qi8.Shape{H: 6, W: 5, C: 3}) || l.Out != (qi8.Shape{H: 2, W: 3, C: 4}) {
		t.Errorf("in %+v out %+v", l.In, l.Out)
	}
	if l.InQ != (qnet.Quant{Scale: 1.0 / 128, ZP: -1}) || l.OutQ != (qnet.Quant{Scale: 0.05, ZP: -128}) {
		t.Errorf("quant in %+v out %+v", l.InQ, l.OutQ)
	}
	// RELU6 at scale 0.05, zero point -128: [-128, -128+120]
	if l.ActMin != -128 || l.ActMax != -8 || l.Round != qi8.RoundTFLite || l.WZP != 0 {
		t.Errorf("act [%d, %d] round %v wzp %d", l.ActMin, l.ActMax, l.Round, l.WZP)
	}
	if !slices.Equal(l.Weights, i8(wd)) || !slices.Equal(l.Bias, bv) {
		t.Errorf("weights or bias differ from the file's")
	}
	if len(l.Requant) != 4 {
		t.Fatalf("%d requants, want 4", len(l.Requant))
	}
	for c := range 4 {
		if want := tfliteRQ(t, 1.0/128, scales[c], 0.05); l.Requant[c] != want {
			t.Errorf("requant %d = %+v, want %+v", c, l.Requant[c], want)
		}
	}
}

func TestDepthwiseLayerFields(t *testing.T) {
	b := newMB()
	in := b.act([]int32{1, 5, 4, 3}, 0.04, 2)
	scales := []float32{0.02, 0.01, 0.03}
	w, wd := b.weights([]int32{1, 3, 3, 3}, scales, 3)
	bi, bv := b.bias(3)
	out := b.act([]int32{1, 2, 2, 3}, 0.06, 5)
	b.op(opDepthwiseConv2D, []int32{in, w, bi}, []int32{out}, optDepthwiseConv2D, optsDepthwiseConv2D(padValid, 1, 2, 1, actRelu, 1, 1))
	b.io([]int32{in}, []int32{out})
	g, err := Load(b.bytes())
	if err != nil {
		t.Fatal(err)
	}
	l := g.Layers[0]
	if l.Kind != qnet.DepthwiseConv2D || l.KH != 3 || l.KW != 3 || l.StrideW != 1 || l.StrideH != 2 || l.Padding != qi8.PaddingValid {
		t.Errorf("kind %v kernel %dx%d stride w%d h%d padding %v", l.Kind, l.KH, l.KW, l.StrideW, l.StrideH, l.Padding)
	}
	// RELU at zero point 5: floor 5
	if l.ActMin != 5 || l.ActMax != 127 {
		t.Errorf("act [%d, %d], want [5, 127]", l.ActMin, l.ActMax)
	}
	if !slices.Equal(l.Weights, i8(wd)) || !slices.Equal(l.Bias, bv) {
		t.Errorf("weights or bias differ from the file's")
	}
	for c := range 3 {
		if want := tfliteRQ(t, 0.04, scales[c], 0.06); l.Requant[c] != want {
			t.Errorf("requant %d = %+v, want %+v", c, l.Requant[c], want)
		}
	}
}

// A depthwise layer over one channel with multiplier M loads as a Conv2D whose OHWI weights are the file's
// [1][kh][kw][M] transposed.
func TestDepthwiseOverOneChannelBecomesConvWithTransposedWeights(t *testing.T) {
	b := newMB()
	in := b.act([]int32{1, 5, 4, 1}, 0.02, 3)
	scales := []float32{0.01, 0.02, 0.015}
	w, wd := b.weights([]int32{1, 2, 2, 3}, scales, 3)
	out := b.act([]int32{1, 5, 4, 3}, 0.03, -7)
	b.op(opDepthwiseConv2D, []int32{in, w, -1}, []int32{out}, optDepthwiseConv2D, optsDepthwiseConv2D(padSame, 1, 1, 3, actNone, 1, 1))
	b.io([]int32{in}, []int32{out})
	g, err := Load(b.bytes())
	if err != nil {
		t.Fatal(err)
	}
	l := g.Layers[0]
	if l.Kind != qnet.Conv2D || l.Bias != nil {
		t.Fatalf("kind %v bias %v, want Conv2D without bias", l.Kind, l.Bias)
	}
	v := i8(wd)
	for m := range 3 {
		for tap := range 4 {
			if got, want := l.Weights[m*4+tap], v[tap*3+m]; got != want {
				t.Errorf("weight [%d][%d] = %d, want %d", m, tap, got, want)
			}
		}
	}
}

func TestConvRefusals(t *testing.T) {
	build := func(op int32, optType uint8, opts *tableSpec, wShape []int32, wq int32, inC, outC int32) []byte {
		b := newMB()
		in := b.act([]int32{1, 4, 4, inC}, 0.05, 2)
		scales := make([]float32, outC)
		for i := range scales {
			scales[i] = 0.01
		}
		w, _ := b.weights(wShape, scales, wq)
		out := b.act([]int32{1, 4, 4, outC}, 0.03, -4)
		b.op(op, []int32{in, w, -1}, []int32{out}, optType, opts)
		b.io([]int32{in}, []int32{out})
		return b.bytes()
	}
	cases := []struct {
		name   string
		model  []byte
		format bool   // ErrFormat rather than an unsupported operator
		reason string // of the OpError
	}{
		{"conv op with depthwise options", build(opConv2D, optDepthwiseConv2D, optsDepthwiseConv2D(padSame, 1, 1, 1, actNone, 1, 1), []int32{2, 3, 3, 2}, 0, 2, 2), true, ""},
		{"depthwise op with conv options", build(opDepthwiseConv2D, optConv2D, optsConv2D(padSame, 1, 1, actNone, 1, 1), []int32{1, 3, 3, 2}, 3, 2, 2), true, ""},
		{"padding 7", build(opConv2D, optConv2D, optsConv2D(7, 1, 1, actNone, 1, 1), []int32{2, 3, 3, 2}, 0, 2, 2), true, ""},
		{"vertical dilation", build(opConv2D, optConv2D, optsConv2D(padSame, 1, 1, actNone, 1, 2), []int32{2, 3, 3, 2}, 0, 2, 2), false, "dilation is not supported"},
		{"depthwise dilation", build(opDepthwiseConv2D, optDepthwiseConv2D, optsDepthwiseConv2D(padSame, 1, 1, 1, actNone, 2, 1), []int32{1, 3, 3, 2}, 3, 2, 2), false, "dilation is not supported"},
		{"rank 3 weights", build(opConv2D, optConv2D, optsConv2D(padSame, 1, 1, actNone, 1, 1), []int32{3, 3, 2}, 0, 2, 2), false, "weights must be rank 4"},
		{"multiplier 2 over two channels", build(opDepthwiseConv2D, optDepthwiseConv2D, optsDepthwiseConv2D(padSame, 1, 1, 2, actNone, 1, 1), []int32{1, 3, 3, 4}, 3, 2, 4), false, "depthwise channel multiplier > 1 on a multi-channel input is not supported"},
		{"one channel, multiplier 2, three outputs", build(opDepthwiseConv2D, optDepthwiseConv2D, optsDepthwiseConv2D(padSame, 1, 1, 2, actNone, 1, 1), []int32{1, 3, 3, 3}, 3, 1, 3), false, "depthwise channel multiplier > 1 on a multi-channel input is not supported"},
	}
	for _, c := range cases {
		_, err := Load(c.model)
		if c.format {
			if !errors.Is(err, ErrFormat) {
				t.Errorf("%s: %v, want ErrFormat", c.name, err)
			}
			continue
		}
		var oe *OpError
		if !errors.As(err, &oe) || oe.Reason != c.reason {
			t.Errorf("%s: %v, want an OpError with reason %q", c.name, err, c.reason)
		}
	}
}
