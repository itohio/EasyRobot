package layers

import (
	"fmt"
	"math"
	"math/rand"
	"runtime/debug"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

func TestGradCheckDense(t *testing.T) {
	defer deadline(t)()
	for _, in := range []shape.Shape{tensor.NewShape(5), tensor.NewShape(3, 5)} { // one sample and a batch
		in := in
		checkBothPrecisions(t, func(dt tensorTypes.DataType) gradCheck {
			d, err := NewDense(5, 4, WithCanLearn(true), WithDataType(dt), WithRNG(rand.New(rand.NewSource(1))))
			if err != nil {
				t.Fatal(err)
			}
			return gradCheck{name: fmt.Sprintf("Dense%v", []int(in)), layer: d, in: in, dtype: dt}
		})
	}
}

// guard runs a layer's check and turns a panic inside the layer into a failure of that layer only.
func guard(t *testing.T, name string, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("%s: panics: %v\n%s", name, r, layerFrames(debug.Stack()))
		}
	}()
	f()
}

// layerFrames keeps the stack lines of this repository's code (the panic's location), not the runtime's and testing's.
func layerFrames(stack []byte) string {
	var keep []string
	for _, l := range strings.Split(string(stack), "\n") {
		if strings.Contains(l, "EasyRobot/x/") && !strings.Contains(l, "gradcheck") && !strings.HasPrefix(l, "\t") {
			keep = append(keep, "\t"+strings.SplitN(l, "(0x", 2)[0])
		}
	}
	if len(keep) > 5 {
		keep = keep[:5]
	}
	return strings.Join(keep, "\n")
}

func sh(dims ...int) shape.Shape { return tensor.NewShape(dims...) }

func TestGradCheckActivations(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		name string
		mk   func() types.Layer
		in   shape.Shape
	}{
		{"ReLU", func() types.Layer { return NewReLU("relu") }, sh(2, 6)},
		{"Sigmoid", func() types.Layer { return NewSigmoid("sigmoid") }, sh(2, 6)},
		{"Tanh", func() types.Layer { return NewTanh("tanh") }, sh(2, 6)},
		{"Softmax dim 1", func() types.Layer { return NewSoftmax("softmax", 1) }, sh(3, 5)},
		{"Softmax dim 0", func() types.Layer { return NewSoftmax("softmax", 0) }, sh(4, 3)},
		{"Softmax rank 3 dim 0", func() types.Layer { return NewSoftmax("softmax", 0) }, sh(2, 3, 4)},
		{"Softmax rank 3 dim 1", func() types.Layer { return NewSoftmax("softmax", 1) }, sh(2, 3, 4)},
		{"Softmax rank 3 dim 2", func() types.Layer { return NewSoftmax("softmax", 2) }, sh(2, 3, 4)},
		{"Softmax rank 4 dim 1", func() types.Layer { return NewSoftmax("softmax", 1) }, sh(2, 2, 3, 4)},
		{"Softmax rank 4 dim 3", func() types.Layer { return NewSoftmax("softmax", 3) }, sh(2, 2, 3, 4)},
		{"Dropout (inference)", func() types.Layer { return NewDropout("dropout") }, sh(2, 6)},
		{"Dropout (training, rate 0)", func() types.Layer { return NewDropout("dropout", WithTrainingMode(true), WithDropoutRate(0)) }, sh(2, 6)},
		{"BatchNorm2D", func() types.Layer { return NewBatchNorm2D(2, 1e-5, 0.1, "bn") }, sh(3, 2, 3, 3)},
	} {
		c := c
		guard(t, c.name, func() {
			checkBothPrecisions(t, func(dt tensorTypes.DataType) gradCheck {
				return gradCheck{name: c.name, layer: c.mk(), in: c.in, dtype: dt}
			})
		})
	}
}

// checkMaker runs checkBothPrecisions for a layer built by mk(dt); a constructor error is fatal.
func checkMaker(t *testing.T, name string, in shape.Shape, mk func(dt tensorTypes.DataType) (types.Layer, error)) {
	t.Helper()
	t.Run(name, func(t *testing.T) {
		guard(t, name, func() {
			checkBothPrecisions(t, func(dt tensorTypes.DataType) gradCheck {
				l, err := mk(dt)
				if err != nil {
					t.Fatalf("%s: %v", name, err)
				}
				return gradCheck{name: name, layer: l, in: in, dtype: dt}
			})
		})
	})
}

func learnable(dt tensorTypes.DataType) []Option {
	return []Option{WithCanLearn(true), WithDataType(dt), WithRNG(rand.New(rand.NewSource(7)))}
}

func TestGradCheckConvolutions(t *testing.T) {
	defer deadline(t)()
	checkMaker(t, "Conv2D 3x3 stride 1 pad 1", sh(2, 2, 5, 5), func(dt tensorTypes.DataType) (types.Layer, error) {
		return NewConv2D(2, 3, 3, 3, 1, 1, 1, 1, learnable(dt)...)
	})
	checkMaker(t, "Conv2D 2x3 stride 2x1 pad 0", sh(1, 2, 6, 5), func(dt tensorTypes.DataType) (types.Layer, error) {
		return NewConv2D(2, 2, 2, 3, 2, 1, 0, 0, learnable(dt)...)
	})
	checkMaker(t, "Conv1D k3 stride 1 pad 1", sh(2, 2, 7), func(dt tensorTypes.DataType) (types.Layer, error) {
		return NewConv1D(2, 3, 3, 1, 1, learnable(dt)...)
	})
	checkMaker(t, "Conv1D k2 stride 2 pad 0", sh(1, 2, 8), func(dt tensorTypes.DataType) (types.Layer, error) {
		return NewConv1D(2, 2, 2, 2, 0, learnable(dt)...)
	})
}

func TestGradCheckPooling(t *testing.T) {
	defer deadline(t)()
	// Max pooling: values must be distinct inside every window (a tie has no derivative), which random reals are.
	checkMaker(t, "MaxPool2D 2x2 stride 2", sh(1, 2, 4, 4), func(tensorTypes.DataType) (types.Layer, error) {
		return NewMaxPool2D(2, 2, 2, 2, 0, 0)
	})
	checkMaker(t, "MaxPool2D 3x3 stride 1 pad 1", sh(1, 1, 5, 5), func(tensorTypes.DataType) (types.Layer, error) {
		return NewMaxPool2D(3, 3, 1, 1, 1, 1)
	})
	checkMaker(t, "AvgPool2D 2x2 stride 2", sh(1, 2, 4, 4), func(tensorTypes.DataType) (types.Layer, error) {
		return NewAvgPool2D(2, 2, 2, 2, 0, 0)
	})
	checkMaker(t, "AvgPool2D 3x3 stride 2 pad 1", sh(2, 1, 5, 5), func(tensorTypes.DataType) (types.Layer, error) {
		return NewAvgPool2D(3, 3, 2, 2, 1, 1)
	})
	checkMaker(t, "GlobalAvgPool2D", sh(2, 3, 4, 4), func(tensorTypes.DataType) (types.Layer, error) {
		return NewGlobalAvgPool2D(), nil
	})
}

func TestGradCheckRecurrentAndAttention(t *testing.T) {
	defer deadline(t)()
	// GPTAttention is not checked: Forward panics (it works on Slice views, and Copy/Add/MatMul into a view write at the
	// start of the tensor, not at the view) and Backward is a placeholder that passes the gradient through unchanged.
	// Listed in the ER-READ-CODE-19 report; the check below is what a working layer must pass.
	t.Run("GPTAttention", func(t *testing.T) {
		t.Skip("GPTAttention.Forward panics and Backward is a placeholder (identity); see ER-READ-CODE-19")
		checkMaker(t, "GPTAttention [batch 2, seq 3, dim 4] heads 1", sh(2, 3, 4), func(dt tensorTypes.DataType) (types.Layer, error) {
			return NewGPTAttention(4, 1, 8, 0, learnable(dt)...)
		})
	})
	checkMaker(t, "GPTEncoding learned [seq 3, dim 4]", sh(3, 4), func(dt tensorTypes.DataType) (types.Layer, error) {
		return NewGPTEncoding(8, 4, true, learnable(dt)...)
	})
	checkMaker(t, "GPTEncoding sinusoidal [seq 3, dim 4]", sh(3, 4), func(dt tensorTypes.DataType) (types.Layer, error) {
		return NewGPTEncoding(8, 4, false, learnable(dt)...)
	})
}

func TestGradCheckUtilityLayers(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		name string
		mk   func() types.Layer
		in   shape.Shape
	}{
		{"Flatten", func() types.Layer { return NewFlatten(1, 2) }, sh(2, 3, 2)},
		{"Reshape", func() types.Layer { return NewReshape([]int{3, 4}) }, sh(2, 6)},
		{"Pad constant", func() types.Layer { return NewPad([]int{1, 2, 0, 1}, 0.5) }, sh(3, 3)},
		{"Pad reflect", func() types.Layer { return NewPadReflect([]int{1, 1, 1, 1}) }, sh(3, 4)},
		{"Unsqueeze", func() types.Layer { return NewUnsqueeze(1) }, sh(2, 3)},
		{"Squeeze", func() types.Layer { return NewSqueeze() }, sh(2, 1, 3)},
		{"Squeeze dims", func() types.Layer { return NewSqueezeDims(1) }, sh(2, 1, 3)},
		{"Transpose", func() types.Layer { return NewTranspose() }, sh(3, 4)},
		{"Transpose dims (1,0)", func() types.Layer { return NewTransposeDims(1, 0) }, sh(3, 4)},
	} {
		c := c
		checkMaker(t, c.name, c.in, func(tensorTypes.DataType) (types.Layer, error) { return c.mk(), nil })
	}
}

// TestGradCheckLSTMBackwardIsUnimplemented pins that LSTM has no backward pass (it says so), so its gradients cannot be
// checked: the layer refuses instead of returning wrong numbers. When Backward is implemented this test fails, which is
// the signal to add LSTM to TestGradCheckRecurrentAndAttention.
func TestGradCheckLSTMBackwardIsUnimplemented(t *testing.T) {
	defer deadline(t)()
	l, err := NewLSTM(4, 3, WithCanLearn(true))
	if err != nil {
		t.Fatal(err)
	}
	if err := l.Init(sh(3, 4)); err != nil {
		t.Fatal(err)
	}
	x := tensor.New(tensor.DTFP32, sh(3, 4))
	if _, err := l.Forward(x); err != nil {
		t.Fatal(err)
	}
	if _, err := l.Backward(tensor.New(tensor.DTFP32, sh(3, 3))); err == nil || !strings.Contains(err.Error(), "not yet implemented") {
		t.Fatalf("LSTM.Backward = %v, want the error \"not yet implemented\"", err)
	}
}

// TestGradCheckGPTEmbedding: the input is token ids (no input gradient), the embedding table is the parameter.
func TestGradCheckGPTEmbedding(t *testing.T) {
	defer deadline(t)()
	for _, in := range []shape.Shape{sh(5), sh(2, 4)} {
		in := in
		name := fmt.Sprintf("GPTEmbedding%v", []int(in))
		t.Run(name, func(t *testing.T) {
			guard(t, name, func() {
				checkBothPrecisions(t, func(dt tensorTypes.DataType) gradCheck {
					e, err := NewGPTEmbedding(6, 3, learnable(dt)...)
					if err != nil {
						t.Fatal(err)
					}
					return gradCheck{
						name: name, layer: e, in: in, dtype: dt, noInputGrad: true,
						// token ids with repeats, so that gradients of one row accumulate
						input: func(r *rand.Rand, n int) []float64 {
							v := make([]float64, n)
							for i := range v {
								v[i] = float64(r.Intn(4))
							}
							return v
						},
					}
				})
			})
		})
	}
}

// TestGradCheckConcatenate: the layer has several inputs, so it is checked through ForwardMulti and BackwardMulti, with
// the same loss and the same difference quotient as checkLayerGradients, once per input element.
func TestGradCheckConcatenate(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		name   string
		dim    int
		shapes []shape.Shape
	}{
		{"dim 1", 1, []shape.Shape{sh(2, 3), sh(2, 2), sh(2, 1)}},
		{"dim 0", 0, []shape.Shape{sh(2, 3), sh(3, 3)}},
	} {
		c := c
		t.Run(c.name, func(t *testing.T) {
			guard(t, c.name, func() {
				r := rand.New(rand.NewSource(3))
				layer := NewConcatenate(c.dim)
				inputs := make([]tensorTypes.Tensor, len(c.shapes))
				for i, s := range c.shapes {
					inputs[i] = tensor.New(tensor.DTFP32, s)
					for j := 0; j < inputs[i].Size(); j++ {
						inputs[i].SetAt(2*r.Float64()-1, j)
					}
				}
				layer.SetInputs(inputs)
				shapes := make([][]int, len(c.shapes))
				for i, s := range c.shapes {
					shapes[i] = s.ToSlice()
				}
				if err := layer.InitMulti(shapes); err != nil {
					t.Fatal(err)
				}
				out, err := layer.ForwardMulti(inputs)
				if err != nil {
					t.Fatal(err)
				}
				g := tensor.New(tensor.DTFP32, out.Shape())
				gv := make([]float64, out.Size())
				for i := range gv {
					gv[i] = 2*r.Float64() - 1
					g.SetAt(gv[i], i)
				}
				loss := func() float64 {
					o, err := layer.ForwardMulti(inputs)
					if err != nil {
						t.Fatal(err)
					}
					var s float64
					for i := range gv {
						s += o.At(i) * gv[i]
					}
					return s
				}
				grads, err := layer.BackwardMulti(g)
				if err != nil || len(grads) != len(inputs) {
					t.Fatalf("BackwardMulti: %v, %d gradients for %d inputs", err, len(grads), len(inputs))
				}
				worst := 0.0
				for k, in := range inputs {
					ana := make([]float64, in.Size())
					for i := range ana {
						ana[i] = grads[k].At(i)
					}
					for i := range ana {
						w := in.At(i)
						h := stepFor(tensor.DTFP32, w)
						in.SetAt(w+h, i)
						wp := in.At(i)
						lp := loss()
						in.SetAt(w-h, i)
						wm := in.At(i)
						lm := loss()
						in.SetAt(w, i)
						worst = math.Max(worst, relErr((lp-lm)/(wp-wm), ana[i]))
					}
				}
				if worst > 1e-2 {
					t.Errorf("Concatenate %s: worst relative error %.3g exceeds 1e-2", c.name, worst)
				}
				t.Logf("Concatenate %s: worst relative error %.3g", c.name, worst)
			})
		})
	}
}

// TestGPTLayersForwardValues checks the forward values of the embedding and the positional encoding by hand. The gradient
// check only proves that Backward matches Forward, so a Forward that puts the right numbers in the wrong rows needs this.
func TestGPTLayersForwardValues(t *testing.T) {
	defer deadline(t)()

	t.Run("GPTEmbedding picks the table row of each token", func(t *testing.T) {
		table := tensor.FromFloat32(sh(4, 2), []float32{10, 11, 20, 21, 30, 31, 40, 41})
		for _, in := range []struct {
			name string
			ids  tensorTypes.Tensor
			want []float32
		}{
			{"1D", tensor.FromFloat32(sh(3), []float32{2, 0, 3}), []float32{30, 31, 10, 11, 40, 41}},
			{"2D", tensor.FromFloat32(sh(2, 2), []float32{1, 1, 3, 0}), []float32{20, 21, 20, 21, 40, 41, 10, 11}},
		} {
			e, err := NewGPTEmbedding(4, 2, WithWeights(table))
			if err != nil {
				t.Fatal(err)
			}
			if err := e.Init(in.ids.Shape()); err != nil {
				t.Fatal(err)
			}
			out, err := e.Forward(in.ids)
			if err != nil {
				t.Fatal(err)
			}
			for i, w := range in.want {
				if got := float32(out.At(i)); got != w {
					t.Errorf("%s: output[%d] = %v, want %v", in.name, i, got, w)
				}
			}
		}
	})

	t.Run("GPTEncoding adds the encoding of each position", func(t *testing.T) {
		enc := tensor.FromFloat32(sh(4, 2), []float32{100, 101, 200, 201, 300, 301, 400, 401})
		for _, in := range []struct {
			name string
			x    tensorTypes.Tensor
			want []float32
		}{
			{"2D", tensor.FromFloat32(sh(3, 2), []float32{1, 2, 3, 4, 5, 6}), []float32{101, 103, 203, 205, 305, 307}},
			{"3D", tensor.FromFloat32(sh(2, 2, 2), []float32{1, 2, 3, 4, 5, 6, 7, 8}), []float32{101, 103, 203, 205, 105, 107, 207, 209}},
		} {
			e, err := NewGPTEncoding(4, 2, true, WithWeights(enc))
			if err != nil {
				t.Fatal(err)
			}
			if err := e.Init(in.x.Shape()); err != nil {
				t.Fatal(err)
			}
			out, err := e.Forward(in.x)
			if err != nil {
				t.Fatal(err)
			}
			for i, w := range in.want {
				if got := float32(out.At(i)); got != w {
					t.Errorf("%s: output[%d] = %v, want %v", in.name, i, got, w)
				}
			}
		}
	})
}

// TestGradCheckDropoutTraining: the mask is random and redrawn on every Forward, so the difference quotient cannot be
// used. With the mask m recovered from one Forward (out = in*m, every m is 0 or 1/(1-p)), the layer is the linear map
// diag(m): Backward(g) must be g*m, and the kept fraction must be near 1-p.
func TestGradCheckDropoutTraining(t *testing.T) {
	defer deadline(t)()
	const p = 0.3
	layer := NewDropout("dropout", WithTrainingMode(true), WithDropoutRate(p))
	in := sh(40, 25)
	if err := layer.Init(in); err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewSource(5))
	x := tensor.New(tensor.DTFP32, in)
	g := tensor.New(tensor.DTFP32, in)
	for i := 0; i < x.Size(); i++ {
		x.SetAt(0.5+r.Float64(), i)
		g.SetAt(2*r.Float64()-1, i)
	}
	out, err := layer.Forward(x)
	if err != nil {
		t.Fatal(err)
	}
	gi, err := layer.Backward(g)
	if err != nil {
		t.Fatal(err)
	}
	kept := 0
	for i := 0; i < x.Size(); i++ {
		m := out.At(i) / x.At(i)
		switch {
		case math.Abs(m) < 1e-6:
		case math.Abs(m-1/(1-p)) < 1e-5:
			kept++
		default:
			t.Fatalf("element %d: output/input = %v, want 0 or %v", i, m, 1/(1-p))
		}
		if want := g.At(i) * m; math.Abs(gi.At(i)-want) > 1e-6 {
			t.Fatalf("element %d: gradient %v, want gradOutput*mask = %v", i, gi.At(i), want)
		}
	}
	if frac := float64(kept) / float64(x.Size()); math.Abs(frac-(1-p)) > 0.05 {
		t.Errorf("kept fraction %.3f, want about %.2f", frac, 1-p)
	}
}
