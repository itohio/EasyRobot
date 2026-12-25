package iir

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"
)

// gainDb is the magnitude response of b/a at f Hz (sample rate fs) in dB, evaluated in float64 from the float32 coefficients.
func gainDb(b, a []float32, f, fs float64) float64 {
	var nu, de complex128
	for k, c := range b {
		nu += complex(float64(c), 0) * cmplx.Exp(complex(0, -2*math.Pi*f/fs*float64(k)))
	}
	for k, c := range a {
		de += complex(float64(c), 0) * cmplx.Exp(complex(0, -2*math.Pi*f/fs*float64(k)))
	}
	return 20 * math.Log10(cmplx.Abs(nu/de))
}

const halfPower = -3.0103 // dB: the cutoff of a Butterworth filter, 1/sqrt(2)

func near(t *testing.T, what string, got, want, tol float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > tol {
		t.Errorf("%s: %.3f dB, want %.3f +- %.2f", what, got, want, tol)
	}
}

// TestButterworthLowPass_Cutoff: -3 dB at the cutoff, 0 dB at DC (guard: the documented design).
func TestButterworthLowPass_Cutoff(t *testing.T) {
	defer deadline(t)()
	const fs = 1000.0
	for _, fc := range []float64{20, 100, 250, 400} {
		b, a := NewButterworthLowPass(2, float32(fc), fs).GetCoeffs()
		near(t, fmt.Sprintf("low-pass fc=%g at fc", fc), gainDb(b, a, fc, fs), halfPower, 0.05)
		near(t, fmt.Sprintf("low-pass fc=%g at DC", fc), gainDb(b, a, 1e-3, fs), 0, 0.01)
	}
}

// TestButterworthHighPass_Cutoff: -3 dB at the cutoff, nothing at DC, 0 dB at Nyquist. The design was a low-pass
// mirrored about fs/4, so its -3 dB point was at fs/2 - fc: right only at fs/4 (-19.6 dB at fc = 100 Hz, fs = 1 kHz).
func TestButterworthHighPass_Cutoff(t *testing.T) {
	defer deadline(t)()
	const fs = 1000.0
	for _, fc := range []float64{20, 100, 250, 400} {
		b, a := NewButterworthHighPass(2, float32(fc), fs).GetCoeffs()
		near(t, fmt.Sprintf("high-pass fc=%g at fc", fc), gainDb(b, a, fc, fs), halfPower, 0.05)
		if g := gainDb(b, a, 1e-3, fs); g > -60 {
			t.Errorf("high-pass fc=%g at DC: %.1f dB, want below -60", fc, g)
		}
		near(t, fmt.Sprintf("high-pass fc=%g at Nyquist", fc), gainDb(b, a, 499.999, fs), 0, 0.01+fc/400)
	}
}

var iirBands = [][2]float64{{100, 200}, {10, 20}, {200, 400}, {50, 450}}

// TestButterworthBandPass_Edges: -3 dB at both cutoffs, a zero at DC and at Nyquist, and no gain above 0 dB anywhere.
// With the cutoffs not pre-warped the edges read -3.5/-4.0 dB for 100-200 Hz and -5.4/-9.9 dB for 200-400 Hz at fs = 1 kHz.
func TestButterworthBandPass_Edges(t *testing.T) {
	defer deadline(t)()
	const fs = 1000.0
	for _, e := range iirBands {
		t.Run(fmt.Sprintf("%g-%g", e[0], e[1]), func(t *testing.T) {
			b, a := NewButterworthBandPass(2, float32(e[0]), float32(e[1]), fs).GetCoeffs()
			near(t, "at the low cutoff", gainDb(b, a, e[0], fs), halfPower, 0.1)
			near(t, "at the high cutoff", gainDb(b, a, e[1], fs), halfPower, 0.1)
			if g := gainDb(b, a, 1e-3, fs); g > -40 {
				t.Errorf("at DC: %.1f dB, want below -40", g)
			}
			if g := gainDb(b, a, 499.999, fs); g > -40 {
				t.Errorf("at Nyquist: %.1f dB, want below -40", g)
			}
			peak := math.Inf(-1)
			for f := 1.0; f < 500; f += 0.5 {
				peak = math.Max(peak, gainDb(b, a, f, fs))
			}
			near(t, "peak gain", peak, 0, 0.05)
		})
	}
}

// TestButterworthBandStop_Edges: -3 dB at both cutoffs, 0 dB at DC and at Nyquist, a deep notch between (limited by the
// float32 coefficients: about -30 dB for a band as narrow as 10-20 Hz at fs = 1 kHz).
func TestButterworthBandStop_Edges(t *testing.T) {
	defer deadline(t)()
	const fs = 1000.0
	for _, e := range iirBands {
		t.Run(fmt.Sprintf("%g-%g", e[0], e[1]), func(t *testing.T) {
			b, a := NewButterworthBandStop(2, float32(e[0]), float32(e[1]), fs).GetCoeffs()
			near(t, "at the low cutoff", gainDb(b, a, e[0], fs), halfPower, 0.1)
			near(t, "at the high cutoff", gainDb(b, a, e[1], fs), halfPower, 0.1)
			near(t, "at DC", gainDb(b, a, 1e-3, fs), 0, 0.01)
			near(t, "at Nyquist", gainDb(b, a, 499.999, fs), 0, 0.01)
			// the notch is at the pre-warped geometric centre of the band
			f0 := fs / math.Pi * math.Atan(math.Sqrt(math.Tan(math.Pi*e[0]/fs)*math.Tan(math.Pi*e[1]/fs)))
			if g := gainDb(b, a, f0, fs); g > -25 {
				t.Errorf("at the notch (%.2f Hz): %.1f dB, want below -25", f0, g)
			}
		})
	}
}
