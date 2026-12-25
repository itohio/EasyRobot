package nn

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// lossShapes are the shapes the loss tests run on: the class dimension is the last. Rank 2 is [batch, classes], rank 3 is
// [batch, time, classes] (sequence logits), rank 4 adds a head.
var lossShapes = []shape.Shape{
	tensor.NewShape(4, 5),
	tensor.NewShape(2, 3, 4),
	tensor.NewShape(2, 2, 3, 5),
}

// lossData returns random logits in [-3, 3) and two targets for them: a one-hot class per position, and soft targets that sum
// to 1 over the last dimension.
func lossData(s shape.Shape, seed int64) (logits, oneHot, soft []float32) {
	r := rand.New(rand.NewSource(seed))
	n, c := s.Size(), s[len(s)-1]
	logits, oneHot, soft = make([]float32, n), make([]float32, n), make([]float32, n)
	for i := range logits {
		logits[i] = r.Float32()*6 - 3
	}
	for row := 0; row < n/c; row++ {
		oneHot[row*c+r.Intn(c)] = 1
		sum := 0.0
		w := make([]float64, c)
		for j := range w {
			w[j] = 0.1 + r.Float64()
			sum += w[j]
		}
		for j := range w {
			soft[row*c+j] = float32(w[j] / sum)
		}
	}
	return logits, oneHot, soft
}

// refSoftmaxLast is the softmax over the last dimension of x (rows of c), in float64.
func refSoftmaxLast(x []float32, c int) []float64 {
	out := make([]float64, len(x))
	for row := 0; row < len(x)/c; row++ {
		m := math.Inf(-1)
		for j := 0; j < c; j++ {
			m = math.Max(m, float64(x[row*c+j]))
		}
		sum := 0.0
		for j := 0; j < c; j++ {
			sum += math.Exp(float64(x[row*c+j]) - m)
		}
		for j := 0; j < c; j++ {
			out[row*c+j] = math.Exp(float64(x[row*c+j])-m) / sum
		}
	}
	return out
}

// refCrossEntropy is -sum(t * log(p)) over every element, which is what the doc of CrossEntropyLoss.Compute says ("loss =
// -sum(target * log(pred + epsilon))"): a sum over the batch, not a mean.
func refCrossEntropy(p []float64, t []float32) float64 {
	sum := 0.0
	for i := range p {
		if t[i] != 0 {
			sum += float64(t[i]) * math.Log(p[i])
		}
	}
	return -sum
}

func near(got, want, tol float64) bool {
	return math.Abs(got-want) <= tol*math.Max(1, math.Abs(want))
}

// runLoss runs f, reporting a panic as a failure of the test (with what it panicked with) instead of ending the run.
func runLoss(t *testing.T, f func()) (ok bool) {
	t.Helper()
	defer func() {
		if p := recover(); p != nil {
			t.Errorf("panics: %v", p)
			ok = false
		}
	}()
	f()
	return true
}

func lossName(s shape.Shape, what string) string { return fmt.Sprintf("%v %s", []int(s), what) }

// checkGrad compares a gradient tensor with want element by element (row-major).
func checkGrad(t *testing.T, got tensor.Tensor, want []float64, tol float64) {
	t.Helper()
	if tensor.IsNil(got) || got.Size() != len(want) {
		t.Fatalf("gradient has the wrong size or is nil")
	}
	for i := range want {
		if !near(got.At(i), want[i], tol) {
			t.Fatalf("gradient[%d] = %g, want %g", i, got.At(i), want[i])
		}
	}
}

// The three losses of the package (MSELoss, CrossEntropyLoss, CategoricalCrossEntropy with and without logits), on
// shapes of rank 2, 3 and 4 with the classes last, against references written from their documentation:
//   - MSELoss: mean((pred - target)^2) over every element; gradient 2 * (pred - target) / size;
//   - CrossEntropyLoss and CategoricalCrossEntropy(false): -sum(target * log(pred)); gradient -target / pred;
//   - CategoricalCrossEntropy(true): the same on softmax(pred) over the last dimension; gradient softmax(pred) - target.
func TestLossesOnRank2Rank3Rank4(t *testing.T) {
	for si, s := range lossShapes {
		logits, oneHot, soft := lossData(s, int64(si))
		c := s[len(s)-1]
		probs := refSoftmaxLast(logits, c)
		probs32 := make([]float32, len(probs))
		for i, p := range probs {
			probs32[i] = float32(p)
		}
		for ti, target := range [][]float32{oneHot, soft} {
			tn := []string{"one-hot", "soft"}[ti]
			tt := tensor.FromFloat32(s, target)

			t.Run(lossName(s, "MSE "+tn), func(t *testing.T) {
				pred := tensor.FromFloat32(s, logits)
				ref := 0.0
				grad := make([]float64, len(logits))
				for i := range logits {
					d := float64(logits[i]) - float64(target[i])
					ref += d * d
					grad[i] = 2 * d / float64(len(logits))
				}
				ref /= float64(len(logits))
				var loss float32
				var g tensor.Tensor
				if runLoss(t, func() {
					var err error
					if loss, err = NewMSE().Compute(pred, tt); err != nil {
						t.Fatal(err)
					}
				}) && !near(float64(loss), ref, 2e-5) {
					t.Errorf("Compute = %g, want %g", loss, ref)
				}
				if runLoss(t, func() {
					var err error
					if g, err = NewMSE().Gradient(pred, tt); err != nil {
						t.Fatal(err)
					}
				}) {
					checkGrad(t, g, grad, 2e-5)
				}
			})

			for _, probabilities := range []string{"CrossEntropy", "CategoricalCrossEntropy(false)"} {
				probabilities := probabilities
				t.Run(lossName(s, probabilities+" "+tn), func(t *testing.T) {
					pred := tensor.FromFloat32(s, probs32)
					p64 := make([]float64, len(probs32))
					grad := make([]float64, len(probs32))
					for i, p := range probs32 {
						p64[i] = float64(p)
						grad[i] = -float64(target[i]) / (float64(p) + 1e-10)
					}
					ref := refCrossEntropy(p64, target)
					var lf interface {
						Compute(pred, target tensor.Tensor) (float32, error)
						Gradient(pred, target tensor.Tensor) (tensor.Tensor, error)
					} = NewCrossEntropy()
					if probabilities != "CrossEntropy" {
						lf = NewCategoricalCrossEntropy(false)
					}
					if runLoss(t, func() {
						loss, err := lf.Compute(pred, tt)
						if err != nil {
							t.Fatal(err)
						}
						if !near(float64(loss), ref, 2e-5) {
							t.Errorf("Compute = %g, want %g", loss, ref)
						}
					}) {
					}
					if runLoss(t, func() {
						g, err := lf.Gradient(pred, tt)
						if err != nil {
							t.Fatal(err)
						}
						checkGrad(t, g, grad, 2e-5)
					}) {
					}
				})
			}

			t.Run(lossName(s, "CategoricalCrossEntropy(true) "+tn), func(t *testing.T) {
				pred := tensor.FromFloat32(s, logits)
				lf := NewCategoricalCrossEntropy(true)
				ref := refCrossEntropy(probs, target)
				grad := make([]float64, len(probs))
				for i := range probs {
					grad[i] = probs[i] - float64(target[i])
				}
				runLoss(t, func() {
					loss, err := lf.Compute(pred, tt)
					if err != nil {
						t.Fatal(err)
					}
					if !near(float64(loss), ref, 2e-5) {
						t.Errorf("Compute = %g, want %g", loss, ref)
					}
				})
				runLoss(t, func() {
					g, err := lf.Gradient(pred, tt)
					if err != nil {
						t.Fatal(err)
					}
					checkGrad(t, g, grad, 2e-5)
				})
			})
		}
	}
}

// The gradient of CategoricalCrossEntropy(true) on rank 2 and rank 3 logits is the derivative of its loss: central
// differences of Compute, per logit.
func TestCategoricalCrossEntropyGradientIsTheDerivative(t *testing.T) {
	for _, s := range []shape.Shape{tensor.NewShape(4, 5), tensor.NewShape(2, 3, 4)} {
		t.Run(fmt.Sprint([]int(s)), func(t *testing.T) { checkCategoricalCrossEntropyGradient(t, s) })
	}
}

func checkCategoricalCrossEntropyGradient(t *testing.T, s shape.Shape) {
	t.Helper()
	logits, oneHot, _ := lossData(s, 7)
	target := tensor.FromFloat32(s, oneHot)
	lf := NewCategoricalCrossEntropy(true)
	var grad []float64
	if !runLoss(t, func() {
		g, err := lf.Gradient(tensor.FromFloat32(s, logits), target)
		if err != nil {
			t.Fatal(err)
		}
		for i := 0; i < g.Size(); i++ {
			grad = append(grad, g.At(i))
		}
	}) {
		return
	}
	const h = 1e-2
	for i := range logits {
		loss := func(delta float32) float64 {
			x := append([]float32(nil), logits...)
			x[i] += delta
			v, err := NewCategoricalCrossEntropy(true).Compute(tensor.FromFloat32(s, x), target)
			if err != nil {
				t.Fatal(err)
			}
			return float64(v)
		}
		num := (loss(h) - loss(-h)) / (2 * h)
		if math.Abs(num-grad[i]) > 3e-3 {
			t.Errorf("logit %d: gradient %g, central difference %g", i, grad[i], num)
		}
	}
}
