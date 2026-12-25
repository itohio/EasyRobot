package dsp

import (
	"fmt"
	"math"
	"math/cmplx"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// TestGoertzel_MatchesDFTBin checks the phase, and the amplitude by the convention the code states (2|X[k]|/N, the
// amplitude of a real tone at bin k), against the DFT bin X[k] = sum x[m] exp(-2*pi*i*k*m/N) in float64.
// The tones at DC and Nyquist, where that convention reads twice the tone, are not covered.
func TestGoertzel_MatchesDFTBin(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(7))
	const fs = 1000.0
	for _, n := range []int{1, 2, 3, 7, 8, 64, 100} {
		t.Run(fmt.Sprintf("n=%d", n), func(t *testing.T) {
			x := make([]float32, n)
			for i := range x {
				x[i] = r.Float32()*2 - 1
			}
			for k := 0; k < n; k++ {
				var X complex128
				for m := range x {
					X += complex(float64(x[m]), 0) * cmplx.Exp(complex(0, -2*math.Pi*float64(k*m)/float64(n)))
				}
				g := Goertzel(vec.Vector(x), float32(fs*float64(k)/float64(n)), fs)
				if d := math.Abs(float64(g.Amplitude) - 2*cmplx.Abs(X)/float64(n)); d > 1e-5 {
					t.Fatalf("bin %d: amplitude %v, want %v", k, g.Amplitude, 2*cmplx.Abs(X)/float64(n))
				}
				dp := math.Abs(float64(g.Phase) - cmplx.Phase(X))
				if dp = math.Min(dp, 2*math.Pi-dp); dp > 5e-4 && cmplx.Abs(X) > 1e-3 {
					t.Fatalf("bin %d: phase %v, want %v", k, g.Phase, cmplx.Phase(X))
				}
			}
		})
	}
}

// TestGoertzel_Empty: no samples measure nothing: amplitude and phase 0, not NaN.
func TestGoertzel_Empty(t *testing.T) {
	defer deadline(t)()
	g := Goertzel(vec.Vector(nil), 10, 1000)
	if g.Amplitude != 0 || g.Phase != 0 || g.Frequency != 10 {
		t.Fatalf("Goertzel(empty) = %+v, want amplitude 0, phase 0, frequency 10", g)
	}
	gc := GoertzelC(tensor.New(types.C64, shape.NewShape(0)), 10, 1000)
	if gc.Amplitude != 0 || gc.Phase != 0 || gc.Frequency != 10 {
		t.Fatalf("GoertzelC(empty) = %+v, want amplitude 0, phase 0, frequency 10", gc)
	}
}
