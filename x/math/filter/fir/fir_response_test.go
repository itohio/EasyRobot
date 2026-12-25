package fir

import (
	"math"
	"testing"
)

// gainAt is |H(e^jw)| of the filter's coefficients at f Hz, in float64: the textbook frequency response sum h[k] e^-jwk.
func gainAt(f *FIR, freq, fs float64) float64 {
	w := 2 * math.Pi * freq / fs
	var re, im float64
	for k, c := range f.GetCoeffs() {
		re += float64(c) * math.Cos(w*float64(k))
		im -= float64(c) * math.Sin(w*float64(k))
	}
	return math.Hypot(re, im)
}

const (
	respOrder = 120 // even: the linear-phase centre is a tap
	respFs    = 8000.0
)

func db(g float64) float64 { return 20 * math.Log10(g) }

// The windowed-sinc low-pass has gain 1 in the passband, 1/2 (-6 dB) at the cutoff, and the Hamming window's stopband
// (better than -40 dB) well above it.
func TestLowPassResponse(t *testing.T) {
	f := NewLowPass(respOrder, 1000, respFs)
	if g := gainAt(f, 0, respFs); math.Abs(g-1) > 0.02 {
		t.Errorf("DC gain %.4f", g)
	}
	if g := gainAt(f, 500, respFs); math.Abs(g-1) > 0.02 {
		t.Errorf("passband gain %.4f at 500 Hz", g)
	}
	if g := gainAt(f, 1000, respFs); math.Abs(g-0.5) > 0.03 {
		t.Errorf("gain %.4f at the cutoff, want 0.5", g)
	}
	for _, at := range []float64{1800, 2500, 3500} {
		if d := db(gainAt(f, at, respFs)); d > -40 {
			t.Errorf("%.1f dB at %.0f Hz, want below -40", d, at)
		}
	}
}

// The high-pass is the mirror: 0 at DC and in the low stopband, 1 in the passband and at Nyquist, 1/2 at the cutoff.
func TestHighPassResponse(t *testing.T) {
	f := NewHighPass(respOrder, 1000, respFs)
	if g := gainAt(f, respFs/2, respFs); math.Abs(g-1) > 0.02 {
		t.Errorf("Nyquist gain %.4f", g)
	}
	if g := gainAt(f, 2500, respFs); math.Abs(g-1) > 0.02 {
		t.Errorf("passband gain %.4f at 2500 Hz", g)
	}
	if g := gainAt(f, 1000, respFs); math.Abs(g-0.5) > 0.03 {
		t.Errorf("gain %.4f at the cutoff, want 0.5", g)
	}
	for _, at := range []float64{0, 200, 400} {
		if d := db(gainAt(f, at, respFs)); d > -40 {
			t.Errorf("%.1f dB at %.0f Hz, want below -40", d, at)
		}
	}
}

// The band-pass passes the middle of its band with gain 1 and stops DC and Nyquist.
func TestBandPassResponse(t *testing.T) {
	f := NewBandPass(respOrder, 1000, 2000, respFs)
	if g := gainAt(f, 1500, respFs); math.Abs(g-1) > 0.03 {
		t.Errorf("gain %.4f at the middle of the band", g)
	}
	for _, at := range []float64{0, 300, 3200, 4000} {
		if d := db(gainAt(f, at, respFs)); d > -35 {
			t.Errorf("%.1f dB at %.0f Hz, want below -35", d, at)
		}
	}
}

// The band-stop is the complement: gain 1 at DC and Nyquist, a deep notch in the middle of the band.
func TestBandStopResponse(t *testing.T) {
	f := NewBandStop(respOrder, 1000, 2000, respFs)
	for _, at := range []float64{0, 300, 3200, 4000} {
		if g := gainAt(f, at, respFs); math.Abs(g-1) > 0.03 {
			t.Errorf("gain %.4f at %.0f Hz, want 1", g, at)
		}
	}
	if d := db(gainAt(f, 1500, respFs)); d > -35 {
		t.Errorf("%.1f dB at the middle of the stop band, want below -35", d)
	}
}
