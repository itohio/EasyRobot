package fir

import (
	"fmt"
	"math"
	"math/cmplx"
	"testing"
)

// idealLowPass is the ideal low-pass impulse response 2*fc*sinc(2*fc*n) (fc in cycles per sample, sinc(x) =
// sin(pi*x)/(pi*x)) at offset n from the centre; Oppenheim and Schafer, Discrete-Time Signal Processing, sec. 7.5.
func idealLowPass(fc, n float64) float64 {
	if n == 0 {
		return 2 * fc
	}
	return math.Sin(2*math.Pi*fc*n) / (math.Pi * n)
}

// idealBand is the ideal band-pass impulse response between f1 and f2 cycles per sample: the difference of two low-pass ones.
func idealBand(f1, f2, n float64) float64 { return idealLowPass(f2, n) - idealLowPass(f1, n) }

func hammingRef(i, order int) float64 {
	return 0.54 - 0.46*math.Cos(2*math.Pi*float64(i)/float64(order))
}

// delta is 1 at the centre n = 0 and 0 elsewhere (the all-pass).
func delta(n float64) float64 {
	if n == 0 {
		return 1
	}
	return 0
}

func checkCoeffs(t *testing.T, got []float32, order int, ideal func(n float64) float64) {
	t.Helper()
	if len(got) != order+1 {
		t.Fatalf("%d coefficients, want %d", len(got), order+1)
	}
	for i, c := range got {
		n := float64(i) - float64(order)/2
		want := ideal(n) * hammingRef(i, order)
		if math.Abs(float64(c)-want) > 2e-6 {
			t.Fatalf("h[%d] = %v, want %v (windowed ideal response at n = %v)", i, c, want, n)
		}
	}
}

// TestFIRDesigns_MatchWindowedIdeal: the four designs are the ideal impulse responses (low-pass, its complement,
// the band between two cutoffs, its complement) times a Hamming window, centred on order/2.
func TestFIRDesigns_MatchWindowedIdeal(t *testing.T) {
	defer deadline(t)()
	const fs = 1000.0
	for _, order := range []int{16, 32, 64} {
		t.Run(fmt.Sprintf("order=%d", order), func(t *testing.T) {
			f1, f2 := 100/fs, 200/fs
			t.Run("LowPass", func(t *testing.T) {
				checkCoeffs(t, NewLowPass(order, 100, fs).GetCoeffs(), order, func(n float64) float64 { return idealLowPass(f1, n) })
			})
			t.Run("HighPass", func(t *testing.T) {
				checkCoeffs(t, NewHighPass(order, 100, fs).GetCoeffs(), order, func(n float64) float64 { return delta(n) - idealLowPass(f1, n) })
			})
			t.Run("BandPass", func(t *testing.T) {
				checkCoeffs(t, NewBandPass(order, 100, 200, fs).GetCoeffs(), order, func(n float64) float64 { return idealBand(f1, f2, n) })
			})
			t.Run("BandStop", func(t *testing.T) {
				checkCoeffs(t, NewBandStop(order, 100, 200, fs).GetCoeffs(), order, func(n float64) float64 { return delta(n) - idealBand(f1, f2, n) })
			})
		})
	}
}

func gainDb(h []float32, f, fs float64) float64 {
	var s complex128
	for k, c := range h {
		s += complex(float64(c), 0) * cmplx.Exp(complex(0, -2*math.Pi*f/fs*float64(k)))
	}
	return 20 * math.Log10(cmplx.Abs(s))
}

// TestFIRBandPassBandStop_Response: a band-pass has unit gain in the middle of its band and rejects DC and Nyquist, a
// band-stop the other way round. They had +13 dB at DC (band-pass) and +20 to +29 dB (band-stop).
func TestFIRBandPassBandStop_Response(t *testing.T) {
	defer deadline(t)()
	const fs = 1000.0
	bp := NewBandPass(64, 100, 300, fs).GetCoeffs()
	bs := NewBandStop(64, 100, 300, fs).GetCoeffs()
	for _, c := range []struct {
		name   string
		h      []float32
		f      float64
		lo, hi float64 // dB
	}{
		{"bandpass @200 (middle)", bp, 200, -1, 1},
		{"bandpass @DC", bp, 0.01, -120, -30},
		{"bandpass @500 (Nyquist)", bp, 499.99, -120, -30},
		{"bandstop @200 (middle)", bs, 200, -120, -25},
		{"bandstop @DC", bs, 0.01, -1, 1},
		{"bandstop @500 (Nyquist)", bs, 499.99, -1, 1},
	} {
		if g := gainDb(c.h, c.f, fs); g < c.lo || g > c.hi {
			t.Errorf("%s: gain %.2f dB, want within [%v, %v]", c.name, g, c.lo, c.hi)
		}
	}
}

// TestFIRLowPass_OddOrderSymmetric: a windowed-sinc low-pass of odd order is centred between two taps, order/2 =
// 8.5 for order 17, so its impulse response is symmetric (linear phase).
func TestFIRLowPass_OddOrderSymmetric(t *testing.T) {
	defer deadline(t)()
	for _, order := range []int{3, 5, 17, 33} {
		t.Run(fmt.Sprintf("order=%d", order), func(t *testing.T) {
			h := NewLowPass(order, 100, 1000).GetCoeffs()
			for i := range h {
				if d := math.Abs(float64(h[i] - h[order-i])); d > 1e-6 {
					t.Fatalf("h[%d] = %v but h[%d] = %v: not symmetric", i, h[i], order-i, h[order-i])
				}
			}
			checkCoeffs(t, h, order, func(n float64) float64 { return idealLowPass(100.0/1000, n) })
		})
	}
}
