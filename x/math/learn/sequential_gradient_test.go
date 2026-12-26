package learn

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nn"
	"github.com/itohio/EasyRobot/x/math/nn/layers"
	"github.com/itohio/EasyRobot/x/math/nn/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// TestSequential_TanhGradientMatchesFiniteDifference checks the gradients that TrainStep feeds to the optimizer. For the
// 1 -> 2 -> 1 networks of the classification tests (Tanh after the second Dense, and between the two), and for each of the
// four training samples, the gradient of the sample loss L = (pred-target)^2 with respect to every weight and bias, as
// Model.Backward computes it (with the MSE gradient TrainStep uses), is compared with the central difference
// (L(w+h) - L(w-h)) / (wp - wm) of the same loss. wp and wm are the values really stored for w+h and w-h: the weights are
// float32, so w+h is rounded, and dividing by 2h would put that rounding into the gradient.
//
// Dense has no float64 path in the eager tensors (its Forward panics with "unsupported data type: []float64"), so the check
// runs in float32 and the bounds come from the measured noise of float32 differences. Measured over 100 seeds (1552
// gradient vectors with a norm of at least 1e-2, h = 5e-3):
//   - an element differs by at most 2.8e-4 (absolute): the elements are bounded by 1e-3;
//   - a layer's gradient vector (weights and bias together) differs by at most 0.12% (Tanh at the end) and 0.09% (in the
//     middle) of its norm: the vectors are bounded by 0.5%.
//
// The vector bound is what resolves a small error in a derivative. A Tanh derivative scaled by 0.99 (1% off) or 0.98
// (2% off) fails it; it did not fail the earlier bound of 1e-4 + 2% per element, which a gradient that is 2% too small
// satisfies by construction. Vectors with a norm below 1e-2 (saturated Tanh) are left out of the vector bound: there the
// noise of 2e-4 is more than 2% of the gradient and float32 cannot resolve it. They still go through the element bound.
func TestSequential_TanhGradientMatchesFiniteDifference(t *testing.T) {
	defer deadline(t)()
	const (
		h          = 5e-3
		elementTol = 1e-3
		vectorTol  = 5e-3
		minNorm    = 1e-2
		seeds      = 20
	)
	samples := [][2]float32{{0, 0}, {0.5, 0}, {1, 1}, {-0.5, 0}}
	for _, between := range []bool{false, true} {
		for seed := int64(0); seed < seeds; seed++ {
			rng := rand.New(rand.NewSource(seed))
			dense1, err := layers.NewDense(1, 2, layers.WithCanLearn(true), layers.WithRNG(rng))
			if err != nil {
				t.Fatal(err)
			}
			dense2, err := layers.NewDense(2, 1, layers.WithCanLearn(true), layers.WithRNG(rng))
			if err != nil {
				t.Fatal(err)
			}
			b := nn.NewSequentialModelBuilder(tensor.NewShape(1))
			if between {
				b = b.AddLayer(dense1).AddLayer(layers.NewTanh("tanh")).AddLayer(dense2)
			} else {
				b = b.AddLayer(dense1).AddLayer(dense2).AddLayer(layers.NewTanh("tanh"))
			}
			model, err := b.Build()
			if err != nil {
				t.Fatal(err)
			}
			if err := model.Init(tensor.NewShape(1)); err != nil {
				t.Fatal(err)
			}
			for _, s := range samples {
				x := tensor.FromFloat32(tensor.NewShape(1), []float32{s[0]})
				target := tensor.FromFloat32(tensor.NewShape(1), []float32{s[1]})
				loss := func() float64 {
					pred, err := model.Forward(x)
					if err != nil {
						t.Fatal(err)
					}
					d := pred.At(0) - float64(s[1])
					return d * d
				}

				pred, err := model.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				grad, err := nn.NewMSE().Gradient(pred, target)
				if err != nil {
					t.Fatal(err)
				}
				model.ZeroGrad()
				if _, err := model.Backward(grad); err != nil {
					t.Fatal(err)
				}

				for li, layer := range []types.Layer{dense1, dense2} {
					var errSq, normSq float64
					for _, p := range layer.Parameters() {
						for i := 0; i < p.Data.Size(); i++ {
							w := p.Data.At(i)
							p.Data.SetAt(w+h, i)
							wp := p.Data.At(i)
							lp := loss()
							p.Data.SetAt(w-h, i)
							wm := p.Data.At(i)
							lm := loss()
							p.Data.SetAt(w, i)
							num := (lp - lm) / (wp - wm)
							ana := p.Grad.At(i)
							errSq += (num - ana) * (num - ana)
							normSq += ana * ana
							if math.Abs(num-ana) > elementTol {
								t.Errorf("between=%v seed %d x=%v dense%d element %d: backward %.6g, finite difference %.6g",
									between, seed, s[0], li+1, i, ana, num)
							}
						}
					}
					if norm := math.Sqrt(normSq); norm >= minNorm && math.Sqrt(errSq) > vectorTol*norm {
						t.Errorf("between=%v seed %d x=%v dense%d gradient vector: backward norm %.6g, differs from the finite difference by %.3g%% of it",
							between, seed, s[0], li+1, norm, 100*math.Sqrt(errSq)/norm)
					}
				}
			}
		}
	}
}
