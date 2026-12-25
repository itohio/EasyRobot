package nn

import (
	"fmt"
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
)

// refConfidentlyWrong is the loss of a sample whose target is logit 0 while logit 1 is ahead by gap: -log softmax(z)[0] =
// log(1 + e^gap), computed so that it does not overflow.
func refConfidentlyWrong(gap float64) float64 { return gap + math.Log1p(math.Exp(-gap)) }

// CategoricalCrossEntropy(true) is -sum(t * log_softmax(z)) computed exactly: a confidently wrong prediction costs
// what it costs (about the gap), not the epsilon floor of log(p + 1e-10) (23.03) and not 0 where the float32 softmax
// underflows to 0.
func TestCategoricalCrossEntropyFromLogitsIsExactForConfidentlyWrongLogits(t *testing.T) {
	for _, gap := range []float64{0, 5, 10, 15, 20, 30, 60, 100, 110, 200, 1000} {
		for _, s := range []struct {
			name  string
			shape []int
			rows  int
		}{{"rank 2 [1,2]", []int{1, 2}, 1}, {"rank 3 [2,3,2]", []int{2, 3, 2}, 6}} {
			t.Run(fmt.Sprintf("%s gap %g", s.name, gap), func(t *testing.T) {
				sh := tensor.NewShape(s.shape...)
				logits, target := make([]float32, sh.Size()), make([]float32, sh.Size())
				for r := 0; r < s.rows; r++ {
					logits[2*r+1] = float32(gap) // logit 1 is ahead of logit 0 by gap
					target[2*r] = 1              // and the target is logit 0
				}
				got, err := NewCategoricalCrossEntropy(true).Compute(tensor.FromFloat32(sh, logits), tensor.FromFloat32(sh, target))
				if err != nil {
					t.Fatal(err)
				}
				want := float64(s.rows) * refConfidentlyWrong(gap)
				if !near(float64(got), want, 1e-5) {
					t.Errorf("gap %g: loss %g, want %g", gap, got, want)
				}
			})
		}
	}
}

// A class whose logit is -Inf (masked out) has probability 0: with target 0 on it, it adds nothing to the loss (not NaN);
// with the target on it, the loss is +Inf.
func TestCategoricalCrossEntropyFromLogitsWithMaskedClasses(t *testing.T) {
	sh := tensor.NewShape(2, 3)
	inf := float32(math.Inf(-1))
	logits := tensor.FromFloat32(sh, []float32{0, 0, inf, 1, inf, 1})
	ok := tensor.FromFloat32(sh, []float32{1, 0, 0, 0, 0, 1})
	got, err := NewCategoricalCrossEntropy(true).Compute(logits, ok)
	if err != nil {
		t.Fatal(err)
	}
	if want := 2 * math.Log(2); !near(float64(got), want, 1e-5) {
		t.Errorf("loss with masked classes %g, want %g", got, want)
	}
	bad := tensor.FromFloat32(sh, []float32{0, 0, 1, 0, 0, 1})
	got, err = NewCategoricalCrossEntropy(true).Compute(logits, bad)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsInf(float64(got), 1) {
		t.Errorf("loss with the target on a class of probability 0 is %g, want +Inf", got)
	}
}
