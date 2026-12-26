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

// TestSequential_TanhGradientMatchesFiniteDifference checks the gradients that TrainStep feeds to the optimizer: for the
// 1 -> 2 -> 1 networks of the classification tests (Tanh after the second Dense, and between the two), the gradient of
// the sample loss (pred-target)^2 with respect to every weight and bias, as the model's Backward computes it, is compared
// with the central difference (L(w+h) - L(w-h)) / 2h of the same loss.
//
// The network is float32, so the quotient carries rounding noise of about eps/h = 2e-5 absolute (h = 5e-3, the optimum
// between that and the O(h^2) truncation error). The bound is therefore 1e-4 absolute plus 2% of the larger gradient; the
// largest error observed over these seeds is 2e-5 absolute and 0.9% relative, on a gradient of 1e-3. A wrong derivative
// (for instance 1-tanh instead of 1-tanh^2) is off by tens of percent of the gradient and fails it.
func TestSequential_TanhGradientMatchesFiniteDifference(t *testing.T) {
	defer deadline(t)()
	const h = 5e-3
	samples := [][2]float32{{0, 0}, {0.5, 0}, {1, 1}, {-0.5, 0}}
	for _, between := range []bool{false, true} {
		for seed := int64(0); seed < 5; seed++ {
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
					out, err := model.Forward(x)
					if err != nil {
						t.Fatal(err)
					}
					d := out.At(0) - float64(s[1])
					return d * d
				}

				out, err := model.Forward(x)
				if err != nil {
					t.Fatal(err)
				}
				grad, err := nn.NewMSE().Gradient(out, target)
				if err != nil {
					t.Fatal(err)
				}
				model.ZeroGrad()
				if _, err := model.Backward(grad); err != nil {
					t.Fatal(err)
				}

				for li, layer := range []types.Layer{dense1, dense2} {
					for _, p := range layer.Parameters() {
						for i := 0; i < p.Data.Size(); i++ {
							w := p.Data.At(i)
							p.Data.SetAt(w+h, i)
							lp := loss()
							p.Data.SetAt(w-h, i)
							lm := loss()
							p.Data.SetAt(w, i)
							num := (lp - lm) / (2 * h)
							ana := p.Grad.At(i)
							if tol := 1e-4 + 0.02*math.Max(math.Abs(num), math.Abs(ana)); math.Abs(num-ana) > tol {
								t.Errorf("between=%v seed %d x=%v dense%d param element %d: backward %.6g, finite difference %.6g",
									between, seed, s[0], li+1, i, ana, num)
							}
						}
					}
				}
			}
		}
	}
}
