package qnet

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
)

// Characterisation of Graph.checkLayer through Check (params bound) and
// checkShapes (no parameter binding).

var (
	ckS  = qi8.Shape{H: 2, W: 2, C: 3}
	ckQ  = Quant{Scale: 0.05, ZP: 1}
	ckQ2 = Quant{Scale: 0.1, ZP: -4}
)

func ckRQ(t testing.TB) qi8.Requant {
	t.Helper()
	r, err := qi8.QuantizeMultiplier(0.01)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

// ckFin sets Out from OutShape when it is not given.
func ckFin(l Layer) Layer {
	if out, err := l.OutShape(); err == nil && l.Out == (qi8.Shape{}) {
		l.Out = out
	}
	return l
}

func ckProducer() Layer {
	return Layer{Kind: ReLU, In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ}
}

func ckConv(t testing.TB) Layer {
	rq := ckRQ(t)
	return Layer{Kind: Conv2D, In: ckS, Out: qi8.Shape{H: 2, W: 2, C: 4}, InQ: ckQ, OutQ: ckQ2,
		KH: 1, KW: 1, StrideH: 1, StrideW: 1, Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127,
		Weights: make([]int8, 12), Bias: make([]int32, 4), Requant: []qi8.Requant{rq, rq, rq, rq}}
}

func ckDW(t testing.TB) Layer {
	rq := ckRQ(t)
	return Layer{Kind: DepthwiseConv2D, In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ2,
		KH: 3, KW: 3, StrideH: 1, StrideW: 1, Padding: qi8.PaddingSame, ActMin: -128, ActMax: 127,
		Weights: make([]int8, 27), Bias: make([]int32, 3), Requant: []qi8.Requant{rq, rq, rq}}
}

func ckFC(t testing.TB) Layer {
	rq := ckRQ(t)
	return Layer{Kind: FullyConnected, In: ckS, Out: qi8.Shape{H: 1, W: 1, C: 2}, InQ: ckQ, OutQ: ckQ2,
		ActMin: -128, ActMax: 127, Weights: make([]int8, 24), Bias: make([]int32, 2), Requant: []qi8.Requant{rq, rq}}
}

func ckAdd(t testing.TB) Layer {
	rq, err := qi8.QuantizeAddMultipliers(1, 1)
	if err != nil {
		t.Fatal(err)
	}
	return Layer{Kind: Add, From: []int{0, 0}, In: ckS, Out: ckS, InQ: ckQ, In2Q: ckQ, OutQ: ckQ2,
		ActMin: -128, ActMax: 127, AddRQ: rq}
}

func ckMul(t testing.TB, from []int, in2q Quant) Layer {
	return Layer{Kind: Mul, From: from, In: ckS, Out: ckS, InQ: ckQ, In2Q: in2q, OutQ: ckQ2,
		ActMin: -128, ActMax: 127, RQ: ckRQ(t)}
}

func ckConst(shape qi8.Shape, q Quant) Layer {
	return Layer{Kind: Const, In: shape, Out: shape, InQ: q, OutQ: q, Weights: make([]int8, shape.Len())}
}

func ckSoftmax(t testing.TB) Layer {
	sp, err := qi8.QuantizeSoftmax(1, ckQ.Scale)
	if err != nil {
		t.Fatal(err)
	}
	return Layer{Kind: Softmax, In: ckS, Out: ckS, InQ: ckQ, OutQ: SoftmaxOutQuant, SoftmaxParams: sp}
}

func ckLogistic(t testing.TB) Layer {
	lp, err := qi8.QuantizeLogistic(ckQ.Scale, ckQ.ZP)
	if err != nil {
		t.Fatal(err)
	}
	return Layer{Kind: Logistic, In: ckS, Out: ckS, InQ: ckQ, OutQ: LogisticOutQuant, LogisticParams: &lp}
}

func ckConcat() Layer {
	return Layer{Kind: Concat, From: []int{0, 0}, In: ckS, Out: qi8.Shape{H: 2, W: 2, C: 6}, InQ: ckQ, OutQ: ckQ, Axis: 2}
}

func ckRequantize(t testing.TB) Layer {
	return Layer{Kind: Requantize, In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ2, RQ: ckRQ(t)}
}

// ckAfter returns [producer, l].
func ckAfter(l Layer) []Layer { return []Layer{ckProducer(), l} }

type ckCase struct {
	name   string
	layers []Layer
	idx    int   // layer Check blames
	full   error // Check
	shapes error // checkShapes
}

func ckCases(t testing.TB) []ckCase {
	rq := ckRQ(t)
	var cs []ckCase
	// ok adds a case valid in both modes; bad adds a case refused in both
	// modes; late adds a case valid without params but refused with them.
	ok := func(name string, ls ...Layer) {
		cs = append(cs, ckCase{name: name, layers: ls, idx: -1})
	}
	bad := func(name string, idx int, err error, ls ...Layer) {
		cs = append(cs, ckCase{name: name, layers: ls, idx: idx, full: err, shapes: err})
	}
	late := func(name string, idx int, err error, ls ...Layer) {
		cs = append(cs, ckCase{name: name, layers: ls, idx: idx, full: err})
	}
	mod := func(l Layer, f func(*Layer)) Layer { f(&l); return l }
	norq := func(l *Layer) { l.Requant = nil }
	_ = norq

	// Accepted layer kinds, at layer 0 and after a producer.
	acc := map[string]Layer{
		"conv": ckConv(t), "dw": ckDW(t), "fc": ckFC(t),
		"maxpool":       {Kind: MaxPool2D, In: ckS, Out: qi8.Shape{H: 1, W: 1, C: 3}, InQ: ckQ, OutQ: ckQ, KH: 2, KW: 2, StrideH: 2, StrideW: 2, Padding: qi8.PaddingValid},
		"avgpool":       {Kind: AvgPool2D, In: ckS, Out: qi8.Shape{H: 1, W: 1, C: 3}, InQ: ckQ, OutQ: ckQ, KH: 2, KW: 2, StrideH: 2, StrideW: 2, Padding: qi8.PaddingValid},
		"avgpoolTiesUp": {Kind: AvgPool2D, In: ckS, Out: qi8.Shape{H: 1, W: 1, C: 3}, InQ: ckQ, OutQ: ckQ, KH: 2, KW: 2, StrideH: 2, StrideW: 2, Padding: qi8.PaddingValid, TiesUp: true},
		"relu":          {Kind: ReLU, In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ},
		"relu6":         {Kind: ReLU6, In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ},
		"reshape":       {Kind: Reshape, In: ckS, Out: qi8.Shape{H: 1, W: 1, C: 12}, InQ: ckQ, OutQ: ckQ},
		"softmax":       ckSoftmax(t), "logistic": ckLogistic(t),
		"mean":      {Kind: Mean, In: ckS, Out: qi8.Shape{H: 1, W: 1, C: 3}, InQ: ckQ, OutQ: ckQ2, RQ: rq},
		"requant":   ckRequantize(t),
		"pad":       {Kind: Pad, In: ckS, Out: qi8.Shape{H: 3, W: 2, C: 3}, InQ: ckQ, OutQ: ckQ2, Pads: [6]int{1, 0, 0, 0, 0, 0}},
		"nearest":   {Kind: ResizeNearest, In: ckS, Out: qi8.Shape{H: 4, W: 4, C: 3}, InQ: ckQ, OutQ: ckQ2},
		"bilinear":  {Kind: ResizeBilinear, In: ckS, Out: qi8.Shape{H: 4, W: 4, C: 3}, InQ: ckQ, OutQ: ckQ2},
		"leaky":     {Kind: LeakyReLU, In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ2, RQ: rq, RQAlpha: rq},
		"transpose": {Kind: Transpose, In: ckS, Out: qi8.Shape{H: 3, W: 2, C: 2}, InQ: ckQ, OutQ: ckQ, Perm: [3]int{2, 0, 1}},
	}
	for name, l := range acc {
		ok("accept/"+name+"/layer0", l)
		ok("accept/"+name+"/after", ckProducer(), l)
	}
	ok("accept/add", ckProducer(), ckAdd(t))
	ok("accept/add/tflite", ckProducer(), mod(ckAdd(t), func(l *Layer) {
		l.Round = qi8.RoundTFLite
		a, err := qi8.QuantizeAddTFLite(1, 1, 1)
		if err != nil {
			t.Fatal(err)
		}
		l.AddTFLite = a
	}))
	ok("accept/mul/same", ckProducer(), mod(ckConst(ckS, ckQ2), func(*Layer) {}), ckMul(t, []int{0, 1}, ckQ2))
	ok("accept/mul/1x1xC", ckProducer(), ckConst(qi8.Shape{H: 1, W: 1, C: 3}, ckQ2), ckMul(t, []int{0, 1}, ckQ2))
	ok("accept/mul/1x1x1", ckProducer(), ckConst(qi8.Shape{H: 1, W: 1, C: 1}, ckQ2), ckMul(t, []int{0, 1}, ckQ2))
	ok("accept/mul/perpixel", ckProducer(), ckConst(qi8.Shape{H: 2, W: 2, C: 1}, ckQ2),
		mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.PerPixel = true }))
	ok("accept/concat", ckProducer(), ckConcat())
	ok("accept/concat/nilFrom", ckProducer(), mod(ckConcat(), func(l *Layer) { l.From = nil; l.Out = ckS }))
	ok("accept/concat/axis0", ckProducer(), mod(ckConcat(), func(l *Layer) { l.Axis = 0; l.Out = qi8.Shape{H: 4, W: 2, C: 3} }))
	ok("accept/concat/axis1", ckProducer(), mod(ckConcat(), func(l *Layer) { l.Axis = 1; l.Out = qi8.Shape{H: 2, W: 4, C: 3} }))
	ok("accept/concat/rescale", ckProducer(), ckRequantize(t), mod(ckConcat(), func(l *Layer) {
		l.From = []int{0, 1}
		l.Rescale = []*[256]int8{nil, {}}
	}))
	ok("accept/const/afterProducer", ckProducer(), ckConst(qi8.Shape{H: 5, W: 1, C: 2}, ckQ2))
	ok("accept/const/otherInQ", ckProducer(), ckConst(ckS, ckQ2), ckAdd(t))
	ok("accept/outputsIgnoredHere", ckProducer())

	// checkFrom.
	bad("from/out of range", 1, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{5} }))
	bad("from/self", 1, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{1} }))
	bad("from/below -1", 1, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{-2} }))
	bad("from/empty non-nil", 1, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{} }))
	bad("from/too many for single input", 1, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{0, 0} }))
	bad("from/layer0 reads layer 0", 0, ErrShape, mod(ckProducer(), func(l *Layer) { l.From = []int{0} }))
	ok("from/layer0 reads input", mod(ckProducer(), func(l *Layer) { l.From = []int{-1} }))
	bad("from/add nil", 1, ErrShape, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.From = nil }))
	bad("from/add one", 1, ErrShape, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.From = []int{0} }))
	bad("from/add three", 1, ErrShape, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.From = []int{0, 0, 0} }))
	bad("from/concat empty", 1, ErrShape, ckProducer(), mod(ckConcat(), func(l *Layer) { l.From = []int{} }))
	bad("from/const with From", 1, ErrShape, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.From = []int{0} }))
	bad("from/const at layer 0", 0, ErrShape, ckConst(ckS, ckQ))
	bad("from/add layer0 reads layer 0", 0, ErrShape, ckAdd(t))

	// OutShape and Out.
	bad("kind/zero", 1, ErrKind, ckProducer(), Layer{In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ})
	bad("kind/unknown", 1, ErrKind, ckProducer(), Layer{Kind: 99, In: ckS, Out: ckS, InQ: ckQ, OutQ: ckQ})
	bad("shape/In not positive", 0, ErrShape, mod(ckProducer(), func(l *Layer) { l.In.C = 0 }))
	bad("shape/conv bad geometry", 1, ErrShape, ckProducer(), mod(ckConv(t), func(l *Layer) { l.KH = 0 }))
	bad("shape/Out differs", 1, ErrShape, ckProducer(), mod(ckConv(t), func(l *Layer) { l.Out.W = 3 }))
	bad("shape/Out differs layer0", 0, ErrShape, mod(ckProducer(), func(l *Layer) { l.Out.H = 1 }))
	bad("shape/concat axis range", 1, ErrShape, ckProducer(), mod(ckConcat(), func(l *Layer) { l.Axis = 3 }))
	bad("shape/bilinear halfpixel+align", 1, ErrShape, ckProducer(), mod(acc["bilinear"], func(l *Layer) { l.AlignCorners = true; l.HalfPixel = true }))

	// Quantisation validity.
	for _, v := range []float32{0, -1, float32(math.NaN()), float32(math.Inf(1))} {
		bad("quant/InQ scale", 0, ErrQuant, mod(ckProducer(), func(l *Layer) { l.InQ.Scale = v; l.OutQ.Scale = ckQ.Scale }))
		bad("quant/OutQ scale", 0, ErrQuant, mod(ckProducer(), func(l *Layer) { l.OutQ.Scale = v }))
	}
	ok("quant/zp extremes", mod(ckProducer(), func(l *Layer) { l.InQ.ZP = -128; l.OutQ.ZP = -128 }))

	// Producer agreement.
	bad("producer/In differs", 1, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.In.C = 2; l.Out.C = 2 }))
	bad("producer/InQ differs", 1, ErrQuant, ckProducer(), mod(ckProducer(), func(l *Layer) { l.InQ = ckQ2; l.OutQ = ckQ2 }))
	bad("producer/shape reported before quant", 1, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.In.C = 2; l.Out.C = 2; l.InQ = ckQ2; l.OutQ = ckQ2 }))
	bad("producer/graph input shape", 2, ErrShape, ckProducer(), ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{-1}; l.In.H = 1; l.Out.H = 1 }))
	bad("producer/graph input quant", 2, ErrQuant, ckProducer(), ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{-1}; l.InQ = ckQ2; l.OutQ = ckQ2 }))
	ok("producer/From -1 reads input", ckProducer(), mod(ckProducer(), func(l *Layer) { l.From = []int{-1} }))
	bad("producer/From names a later shape", 2, ErrShape, ckProducer(), mod(acc["mean"], func(l *Layer) { l.OutQ = ckQ }), mod(ckProducer(), func(l *Layer) { l.From = []int{1} }))

	// Add and Mul second input.
	bad("add/second shape differs", 2, ErrShape, ckProducer(), ckConst(qi8.Shape{H: 1, W: 1, C: 3}, ckQ), mod(ckAdd(t), func(l *Layer) { l.From = []int{0, 1} }))
	bad("add/perpixel", 1, ErrShape, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.PerPixel = true }))
	bad("add/In2Q differs", 1, ErrQuant, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.In2Q = ckQ2 }))
	bad("add/In2Q invalid", 1, ErrQuant, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.In2Q = Quant{} }))
	bad("mul/second differs", 2, ErrShape, ckProducer(), ckConst(qi8.Shape{H: 1, W: 2, C: 3}, ckQ2), ckMul(t, []int{0, 1}, ckQ2))
	bad("mul/In2Q differs", 2, ErrQuant, ckProducer(), ckConst(ckS, ckQ2), ckMul(t, []int{0, 1}, ckQ))
	bad("mul/1x1xC with PerPixel", 2, ErrShape, ckProducer(), ckConst(qi8.Shape{H: 1, W: 1, C: 3}, ckQ2),
		mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.PerPixel = true }))
	bad("mul/HxWx1 without PerPixel", 2, ErrShape, ckProducer(), ckConst(qi8.Shape{H: 2, W: 2, C: 1}, ckQ2), ckMul(t, []int{0, 1}, ckQ2))
	bad("mul/PerPixel with same shape", 2, ErrShape, ckProducer(), ckConst(ckS, ckQ2),
		mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.PerPixel = true }))
	bad("mul/1x1x1 with PerPixel", 2, ErrShape, ckProducer(), ckConst(qi8.Shape{H: 1, W: 1, C: 1}, ckQ2),
		mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.PerPixel = true }))
	// PerPixel needs C > 1 and H*W > 1: a 2×2×1 input with a 2×2×1 operand is the same shape.
	ok("mul/C1 same shape", mod(ckConst(qi8.Shape{H: 1, W: 1, C: 1}, ckQ), func(l *Layer) { l.Kind = ReLU; l.Weights = nil }),
		mod(ckConst(qi8.Shape{H: 1, W: 1, C: 1}, ckQ), func(l *Layer) {}),
		mod(ckMul(t, []int{0, 1}, ckQ), func(l *Layer) { l.In = qi8.Shape{H: 1, W: 1, C: 1}; l.Out = l.In; l.OutQ = ckQ }))
	bad("mul/PerPixel when C is 1", 2, ErrShape,
		mod(ckProducer(), func(l *Layer) { l.In.C = 1; l.Out.C = 1 }),
		ckConst(qi8.Shape{H: 2, W: 2, C: 1}, ckQ2),
		mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.In.C = 1; l.Out.C = 1; l.PerPixel = true }))
	bad("mul/PerPixel when H*W is 1", 2, ErrShape,
		mod(ckProducer(), func(l *Layer) { l.In = qi8.Shape{H: 1, W: 1, C: 3}; l.Out = l.In }),
		ckConst(qi8.Shape{H: 1, W: 1, C: 1}, ckQ2),
		mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.In = qi8.Shape{H: 1, W: 1, C: 3}; l.Out = l.In; l.PerPixel = true }))

	// Output quantisation rules.
	bad("softmax/OutQ", 1, ErrQuant, ckProducer(), mod(ckSoftmax(t), func(l *Layer) { l.OutQ = ckQ }))
	bad("logistic/OutQ", 1, ErrQuant, ckProducer(), mod(ckLogistic(t), func(l *Layer) { l.OutQ = ckQ }))
	bad("maxpool/OutQ", 1, ErrQuant, ckProducer(), mod(acc["maxpool"], func(l *Layer) { l.OutQ = ckQ2 }))
	bad("avgpool/OutQ", 1, ErrQuant, ckProducer(), mod(acc["avgpool"], func(l *Layer) { l.OutQ = ckQ2 }))
	bad("relu/OutQ", 1, ErrQuant, ckProducer(), mod(acc["relu"], func(l *Layer) { l.OutQ = ckQ2 }))
	bad("relu6/OutQ", 1, ErrQuant, ckProducer(), mod(acc["relu6"], func(l *Layer) { l.OutQ = ckQ2 }))
	bad("reshape/OutQ", 1, ErrQuant, ckProducer(), mod(acc["reshape"], func(l *Layer) { l.OutQ = ckQ2 }))
	bad("transpose/OutQ", 1, ErrQuant, ckProducer(), mod(acc["transpose"], func(l *Layer) { l.OutQ = ckQ2 }))
	bad("const/In != Out", 1, ErrShape, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.In = qi8.Shape{H: 1, W: 1, C: 12} }))
	bad("const/InQ != OutQ", 1, ErrQuant, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.OutQ = ckQ2 }))
	bad("const/In != Out at layer 0 is a from error", 0, ErrShape, mod(ckConst(ckS, ckQ), func(l *Layer) { l.In.C = 1 }))
	bad("concat/input quant", 2, ErrQuant, ckProducer(), ckRequantize(t), mod(ckConcat(), func(l *Layer) { l.From = []int{0, 1} }))
	bad("concat/rescale wrong length", 1, ErrParams, ckProducer(), mod(ckConcat(), func(l *Layer) { l.Rescale = []*[256]int8{nil} }))
	bad("concat/rescale slot nil for other quant", 2, ErrQuant, ckProducer(), ckRequantize(t), mod(ckConcat(), func(l *Layer) {
		l.From = []int{0, 1}
		l.Rescale = []*[256]int8{{}, nil}
	}))
	bad("concat/off-axis dim", 2, ErrShape, ckProducer(), mod(ckProducer(), func(l *Layer) { l.In.W = 2; l.Out.W = 2 }), mod(ckConcat(), func(l *Layer) { l.From = []int{0, 0}; l.Axis = 2; l.In.H = 1; l.Out.H = 1 }))
	bad("concat/sum", 1, ErrShape, ckProducer(), mod(ckConcat(), func(l *Layer) { l.Out.C = 5 }))
	bad("concat/Out off axis", 1, ErrShape, ckProducer(), mod(ckConcat(), func(l *Layer) { l.Out.H = 3 }))
	// Quant error beats a shape error inside checkConcat (per-input order), shape beats sum.
	bad("concat/quant before shape of same input", 2, ErrQuant, ckProducer(),
		mod(ckRequantize(t), func(l *Layer) { l.In.W = 2 }), mod(ckConcat(), func(l *Layer) { l.From = []int{0, 1} }))

	// Activation.
	for _, c := range []string{"conv", "dw", "fc"} {
		bad("act/"+c, 1, ErrActivation, ckProducer(), mod(acc[c], func(l *Layer) { l.ActMin = 5; l.ActMax = 4 }))
	}
	bad("act/add", 1, ErrActivation, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.ActMin = 5; l.ActMax = 4 }))
	bad("act/mul", 2, ErrActivation, ckProducer(), ckConst(ckS, ckQ2), mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.ActMin = 5; l.ActMax = 4 }))
	ok("act/mean ignores range", ckProducer(), mod(acc["mean"], func(l *Layer) { l.ActMin = 5; l.ActMax = 4 }))
	ok("act/relu ignores range", ckProducer(), mod(acc["relu"], func(l *Layer) { l.ActMin = 5; l.ActMax = 4 }))
	ok("act/equal bounds", ckProducer(), mod(acc["conv"], func(l *Layer) { l.ActMin = 4; l.ActMax = 4 }))
	bad("act/before param count", 1, ErrActivation, ckProducer(), mod(acc["conv"], func(l *Layer) { l.ActMin = 5; l.ActMax = 4; l.Weights = nil }))

	// Parameters on parameter-free kinds.
	for _, k := range []string{"maxpool", "avgpool", "relu", "relu6", "reshape", "softmax", "logistic", "mean", "requant", "pad", "nearest", "bilinear", "leaky", "transpose"} {
		bad("free/weights/"+k, 1, ErrParams, ckProducer(), mod(acc[k], func(l *Layer) { l.Weights = []int8{1} }))
		bad("free/bias/"+k, 1, ErrParams, ckProducer(), mod(acc[k], func(l *Layer) { l.Bias = []int32{1} }))
		bad("free/requant/"+k, 1, ErrParams, ckProducer(), mod(acc[k], func(l *Layer) { l.Requant = []qi8.Requant{rq} }))
		bad("free/wzp/"+k, 1, ErrParams, ckProducer(), mod(acc[k], func(l *Layer) { l.WZP = 1 }))
	}
	bad("free/weights/add", 1, ErrParams, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.Weights = []int8{1} }))
	bad("free/bias/add", 1, ErrParams, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.Bias = []int32{1} }))
	bad("free/weights/concat", 1, ErrParams, ckProducer(), mod(ckConcat(), func(l *Layer) { l.Weights = []int8{1} }))
	bad("free/bias/const", 1, ErrParams, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.Bias = []int32{1} }))
	bad("free/requant/const", 1, ErrParams, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.Requant = []qi8.Requant{rq} }))
	bad("free/wzp/const", 1, ErrParams, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.WZP = 2 }))
	bad("tiesup/maxpool", 1, ErrParams, ckProducer(), mod(acc["maxpool"], func(l *Layer) { l.TiesUp = true }))
	bad("tiesup/conv", 1, ErrParams, ckProducer(), mod(acc["conv"], func(l *Layer) { l.TiesUp = true }))
	bad("rescale/relu", 1, ErrParams, ckProducer(), mod(acc["relu"], func(l *Layer) { l.Rescale = []*[256]int8{nil} }))
	bad("rescale/conv", 1, ErrParams, ckProducer(), mod(acc["conv"], func(l *Layer) { l.Rescale = []*[256]int8{nil} }))

	// Order of the stages: From, shape, quantisation validity, producer,
	// kind rules, activation, unused parameters, bound parameters.
	bad("order/from before shape", 1, ErrShape, ckProducer(), mod(ckConv(t), func(l *Layer) { l.From = []int{4}; l.KH = 0 }))
	bad("order/shape before quant validity", 0, ErrShape, mod(ckProducer(), func(l *Layer) { l.Out.H = 7; l.InQ.Scale = 0 }))
	bad("order/kind error before shape error", 1, ErrKind, ckProducer(), Layer{Kind: 99, In: qi8.Shape{H: 9, W: 9, C: 9}, InQ: ckQ2})
	bad("order/quant validity before producer", 1, ErrQuant, ckProducer(), mod(ckProducer(), func(l *Layer) { l.In.C = 2; l.Out.C = 2; l.InQ.Scale = 0; l.OutQ.Scale = 0 }))
	bad("order/producer before kind rules", 1, ErrShape, ckProducer(), mod(ckSoftmax(t), func(l *Layer) { l.OutQ = ckQ; l.In.C = 2; l.Out.C = 2 }))
	bad("order/kind rules before activation", 1, ErrQuant, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.In2Q = ckQ2; l.ActMin = 5; l.ActMax = 4 }))
	bad("order/kind rules before unused params", 1, ErrQuant, ckProducer(), mod(ckSoftmax(t), func(l *Layer) { l.OutQ = ckQ; l.Weights = []int8{1} }))
	bad("order/kind rules before tiesup", 1, ErrQuant, ckProducer(), mod(acc["maxpool"], func(l *Layer) { l.OutQ = ckQ2; l.TiesUp = true }))
	bad("order/activation before unused params", 1, ErrActivation, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.ActMin = 5; l.ActMax = 4; l.Weights = []int8{1} }))
	bad("order/activation before tiesup", 1, ErrActivation, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.ActMin = 5; l.ActMax = 4; l.TiesUp = true }))
	bad("order/unused params before bound params", 1, ErrParams, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.AddRQ = qi8.AddRequant{}; l.Round = 7; l.Bias = []int32{1} }))

	// Quantisations that differ in one component only.
	qScale := Quant{Scale: ckQ.Scale * 2, ZP: ckQ.ZP}
	qZP := Quant{Scale: ckQ.Scale, ZP: ckQ.ZP + 1}
	for _, q := range []Quant{qScale, qZP} {
		bad("quant1/producer InQ", 1, ErrQuant, ckProducer(), mod(ckProducer(), func(l *Layer) { l.InQ = q; l.OutQ = q }))
		bad("quant1/add In2Q", 1, ErrQuant, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.In2Q = q }))
		bad("quant1/mul In2Q", 2, ErrQuant, ckProducer(), ckConst(ckS, ckQ2), mod(ckMul(t, []int{0, 1}, q), func(l *Layer) {}))
		bad("quant1/relu OutQ", 1, ErrQuant, ckProducer(), mod(acc["relu"], func(l *Layer) { l.OutQ = q }))
		bad("quant1/maxpool OutQ", 1, ErrQuant, ckProducer(), mod(acc["maxpool"], func(l *Layer) { l.OutQ = q }))
		bad("quant1/const OutQ", 1, ErrQuant, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.OutQ = q }))
		bad("quant1/softmax OutQ", 1, ErrQuant, ckProducer(), mod(ckSoftmax(t), func(l *Layer) {
			l.OutQ = SoftmaxOutQuant
			l.OutQ.Scale *= q.Scale / ckQ.Scale
			l.OutQ.ZP += q.ZP - ckQ.ZP
		}))
		bad("quant1/logistic OutQ", 1, ErrQuant, ckProducer(), mod(ckLogistic(t), func(l *Layer) {
			l.OutQ = LogisticOutQuant
			l.OutQ.Scale *= q.Scale / ckQ.Scale
			l.OutQ.ZP += q.ZP - ckQ.ZP
		}))
		bad("quant1/concat input", 2, ErrQuant, ckProducer(), mod(ckRequantize(t), func(l *Layer) { l.OutQ = q }), mod(ckConcat(), func(l *Layer) { l.From = []int{0, 1} }))
	}

	// Bound parameters (Check only).
	late("add/round", 1, ErrParams, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.Round = 7 }))
	late("add/RQ", 1, ErrParams, ckProducer(), mod(ckAdd(t), func(l *Layer) { l.AddRQ = qi8.AddRequant{} }))
	ok("add/tflite zero multipliers", ckProducer(), mod(ckAdd(t), func(l *Layer) { l.Round = qi8.RoundTFLite }))
	late("add/tflite shift > 0", 1, ErrParams, ckProducer(), mod(ckAdd(t), func(l *Layer) {
		l.Round = qi8.RoundTFLite
		l.AddTFLite = qi8.AddRequantTFLite{A: qi8.Requant{Mult: 1 << 30, Shift: 1}}
	}))
	late("softmax/params", 1, ErrParams, ckProducer(), mod(ckSoftmax(t), func(l *Layer) { l.SoftmaxParams = qi8.SoftmaxParams{} }))
	late("logistic/nil params", 1, ErrParams, ckProducer(), mod(ckLogistic(t), func(l *Layer) { l.LogisticParams = nil }))
	late("mul/round", 2, ErrParams, ckProducer(), ckConst(ckS, ckQ2), mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.Round = 9 }))
	late("mul/RQ", 2, ErrParams, ckProducer(), ckConst(ckS, ckQ2), mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.RQ = qi8.Requant{Mult: 1, Shift: 0} }))
	ok("mul/RQ zero", ckProducer(), ckConst(ckS, ckQ2), mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.RQ = qi8.Requant{} }))
	ok("mul/RQAlpha ignored", ckProducer(), ckConst(ckS, ckQ2), mod(ckMul(t, []int{0, 1}, ckQ2), func(l *Layer) { l.RQAlpha = qi8.Requant{Mult: 1} }))
	late("mean/round", 1, ErrParams, ckProducer(), mod(acc["mean"], func(l *Layer) { l.Round = 3 }))
	late("mean/RQ", 1, ErrParams, ckProducer(), mod(acc["mean"], func(l *Layer) { l.RQ = qi8.Requant{Mult: 5, Shift: 1} }))
	ok("mean/tflite", ckProducer(), mod(acc["mean"], func(l *Layer) { l.Round = qi8.RoundTFLite }))
	late("requant/round", 1, ErrParams, ckProducer(), mod(acc["requant"], func(l *Layer) { l.Round = 3 }))
	late("requant/RQ", 1, ErrParams, ckProducer(), mod(acc["requant"], func(l *Layer) { l.RQ = qi8.Requant{Mult: 1 << 30, Shift: 31} }))
	late("leaky/round", 1, ErrParams, ckProducer(), mod(acc["leaky"], func(l *Layer) { l.Round = 3 }))
	late("leaky/RQ", 1, ErrParams, ckProducer(), mod(acc["leaky"], func(l *Layer) { l.RQ = qi8.Requant{Mult: 1} }))
	late("leaky/RQAlpha", 1, ErrParams, ckProducer(), mod(acc["leaky"], func(l *Layer) { l.RQAlpha = qi8.Requant{Mult: 1} }))
	ok("leaky/RQAlpha zero", ckProducer(), mod(acc["leaky"], func(l *Layer) { l.RQAlpha = qi8.Requant{} }))
	late("const/weights short", 1, ErrParams, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.Weights = make([]int8, 11) }))
	late("const/weights long", 1, ErrParams, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.Weights = make([]int8, 13) }))
	late("const/weights nil", 1, ErrParams, ckProducer(), mod(ckConst(ckS, ckQ), func(l *Layer) { l.Weights = nil }))
	for _, c := range []string{"conv", "dw", "fc"} {
		late("param/round/"+c, 1, ErrParams, ckProducer(), mod(acc[c], func(l *Layer) { l.Round = 5 }))
		ok("param/tflite/"+c, ckProducer(), mod(acc[c], func(l *Layer) { l.Round = qi8.RoundTFLite }))
		late("param/weights short/"+c, 1, ErrParams, ckProducer(), mod(acc[c], func(l *Layer) { l.Weights = l.Weights[1:] }))
		late("param/weights long/"+c, 1, ErrParams, ckProducer(), mod(acc[c], func(l *Layer) { l.Weights = append(l.Weights[:len(l.Weights):len(l.Weights)], 0) }))
		late("param/requant short/"+c, 1, ErrParams, ckProducer(), mod(acc[c], func(l *Layer) { l.Requant = l.Requant[1:] }))
		late("param/requant nil/"+c, 1, ErrParams, ckProducer(), mod(acc[c], func(l *Layer) { l.Requant = nil }))
		late("param/bias wrong/"+c, 1, ErrParams, ckProducer(), mod(acc[c], func(l *Layer) { l.Bias = l.Bias[1:] }))
		ok("param/bias nil/"+c, ckProducer(), mod(acc[c], func(l *Layer) { l.Bias = nil }))
		late("param/requant invalid/"+c, 1, ErrParams, ckProducer(), mod(acc[c], func(l *Layer) {
			l.Requant = append([]qi8.Requant(nil), l.Requant...)
			l.Requant[len(l.Requant)-1] = qi8.Requant{Mult: 1, Shift: 0}
		}))
		ok("param/requant zero entry/"+c, ckProducer(), mod(acc[c], func(l *Layer) {
			l.Requant = append([]qi8.Requant(nil), l.Requant...)
			l.Requant[0] = qi8.Requant{}
		}))
		ok("param/WZP/"+c, ckProducer(), mod(acc[c], func(l *Layer) { l.WZP = 3 }))
	}
	// Kinds with parameters-free checks skip the params stage.
	late("params/earlier layer first", 1, ErrParams, ckProducer(), mod(acc["conv"], func(l *Layer) { l.Weights = nil }))
	bad("params/error index is the first bad layer", 1, ErrQuant, ckProducer(),
		mod(ckProducer(), func(l *Layer) { l.OutQ = ckQ2 }), mod(acc["conv"], func(l *Layer) { l.Weights = nil }))
	return cs
}

func TestCheckLayerCharacterisation(t *testing.T) {
	for _, c := range ckCases(t) {
		t.Run(c.name, func(t *testing.T) {
			ls := make([]Layer, len(c.layers))
			for i := range ls {
				ls[i] = ckFin(c.layers[i])
			}
			g := &Graph{Layers: ls}
			idx, err := g.Check()
			if err != c.full || idx != c.idx {
				t.Fatalf("Check = (%d, %v), want (%d, %v)", idx, err, c.idx, c.full)
			}
			if err != nil && err.Error() != c.full.Error() {
				t.Fatalf("Check error text %q", err.Error())
			}
			if err := g.checkShapes(); err != c.shapes {
				t.Fatalf("checkShapes = %v, want %v", err, c.shapes)
			}
		})
	}
}

func TestCheckLayerErrorText(t *testing.T) {
	want := map[error]string{
		ErrKind:       "qnet: unknown layer kind",
		ErrShape:      "qnet: invalid or mismatched shape",
		ErrQuant:      "qnet: invalid or mismatched quantisation",
		ErrActivation: "qnet: invalid activation range",
		ErrParams:     "qnet: invalid layer parameters",
	}
	seen := map[error]bool{}
	for _, c := range ckCases(t) {
		if c.full != nil {
			seen[c.full] = true
		}
	}
	for err, text := range want {
		if err.Error() != text {
			t.Errorf("%v: text %q, want %q", err, err.Error(), text)
		}
		if !seen[err] {
			t.Errorf("no case reaches %v", err)
		}
	}
}

// checkLayer indexes the layer itself, not via Check.
func TestCheckLayerDirect(t *testing.T) {
	g := &Graph{Layers: []Layer{ckProducer(), ckFin(ckAdd(t))}}
	if err := g.checkLayer(1, true); err != nil {
		t.Fatal(err)
	}
	g.Layers[1].In2Q = ckQ2
	if err := g.checkLayer(0, true); err != nil {
		t.Fatalf("layer 0 unaffected: %v", err)
	}
	if err := g.checkLayer(1, false); err != ErrQuant {
		t.Fatalf("got %v", err)
	}
}

// A ReLU6 layer with a valid scale is never refused: Quantize6(scale, zp) >= zp
// (6/scale > 0, so the rounded sum is >= zp before saturation, and 127 >= zp), which is why
// checkActivation has no ReLU6 branch. Pin the grid so a future change of Quantize6 shows up.
func TestCheckLayerReLU6NeverRefusesValidScale(t *testing.T) {
	for _, s := range []float32{1e-6, 1e-3, 0.0235, 0.5, 1, 6, 6.0 / 255, 100, 1e6, 1e30} {
		for zp := -128; zp <= 127; zp++ {
			q := Quant{Scale: s, ZP: int8(zp)}
			g := &Graph{Layers: []Layer{{Kind: ReLU6, In: ckS, Out: ckS, InQ: q, OutQ: q}}}
			if _, err := g.Check(); err != nil {
				t.Fatalf("scale %v zp %d: %v", s, zp, err)
			}
		}
	}
}
