package iir

import (
	"math"
	"testing"
)

// responseDB is the magnitude of H(e^jw) = B(z)/A(z), z = e^jw, in dB, for the coefficients a filter reports, computed in float64
// at f Hz for sample rate fs.
func responseDB(f *IIR, freq, fs float64) float64 {
	b, a := f.GetCoeffs()
	w := 2 * math.Pi * freq / fs
	var nr, ni, dr, di float64
	for k, c := range b {
		nr += float64(c) * math.Cos(w*float64(k))
		ni -= float64(c) * math.Sin(w*float64(k))
	}
	for k, c := range a {
		dr += float64(c) * math.Cos(w*float64(k))
		di -= float64(c) * math.Sin(w*float64(k))
	}
	return 20 * math.Log10(math.Hypot(nr, ni)/math.Hypot(dr, di))
}

// The high-pass passes nothing at DC, everything at Nyquist, and is 3 dB down at the cutoff (the bilinear transform of
// the first-order analog prototype s/(s+1) with the cutoff pre-warped, K = tan(pi*fc/fs): H(z) = (1 - z^-1)/(1+K) /
// (1 - (1-K)/(1+K) z^-1)).
func TestButterworthHighPassResponse(t *testing.T) {
	for _, tc := range []struct{ fc, fs float64 }{{100, 48000}, {1000, 44100}, {5000, 48000}} {
		f := NewButterworthHighPass(2, float32(tc.fc), float32(tc.fs))
		if db := responseDB(f, 0, tc.fs); db > -60 {
			t.Errorf("fc %v: %.2f dB at DC, want a zero", tc.fc, db)
		}
		if db := responseDB(f, tc.fs/2, tc.fs); math.Abs(db) > 0.05 {
			t.Errorf("fc %v: %.3f dB at Nyquist, want 0", tc.fc, db)
		}
		if db := responseDB(f, tc.fc, tc.fs); math.Abs(db+3.01) > 0.05 {
			t.Errorf("fc %v fs %v: %.3f dB at the cutoff, want -3.01", tc.fc, tc.fs, db)
		}
	}
}

// The band-pass has unity gain at the geometric centre of its band, nothing at DC and at Nyquist, and its -3 dB points sit
// at the two cutoffs (RBJ band-pass with Q = centre/bandwidth, the analog edges mapped by the bilinear transform: the edges
// of a band that is narrow against the sample rate land within 1% of the cutoffs).
func TestButterworthBandPassResponse(t *testing.T) {
	const lo, hi, fs = 1000.0, 1200.0, 48000.0
	f := NewButterworthBandPass(2, lo, hi, fs)
	centre := math.Sqrt(lo * hi)
	if db := responseDB(f, centre, fs); math.Abs(db) > 0.05 {
		t.Errorf("%.3f dB at the centre %.1f Hz, want 0", db, centre)
	}
	if db := responseDB(f, 0, fs); db > -60 {
		t.Errorf("%.2f dB at DC", db)
	}
	if db := responseDB(f, fs/2, fs); db > -60 {
		t.Errorf("%.2f dB at Nyquist", db)
	}
	for _, edge := range []float64{lo, hi} {
		if db := responseDB(f, edge, fs); math.Abs(db+3.01) > 0.15 {
			t.Errorf("%.3f dB at the edge %.0f Hz, want -3 dB", db, edge)
		}
	}
}

// The band-stop has unity gain at DC and at Nyquist, a zero at the geometric centre, and -3 dB at the two cutoffs.
func TestButterworthBandStopResponse(t *testing.T) {
	const lo, hi, fs = 1000.0, 1200.0, 48000.0
	f := NewButterworthBandStop(2, lo, hi, fs)
	centre := math.Sqrt(lo * hi)
	if db := responseDB(f, centre, fs); db > -60 {
		t.Errorf("%.2f dB at the centre %.1f Hz, want a zero", db, centre)
	}
	for _, at := range []float64{0, fs / 2} {
		if db := responseDB(f, at, fs); math.Abs(db) > 0.05 {
			t.Errorf("%.3f dB at %.0f Hz, want 0", db, at)
		}
	}
	for _, edge := range []float64{lo, hi} {
		if db := responseDB(f, edge, fs); math.Abs(db+3.01) > 0.15 {
			t.Errorf("%.3f dB at the edge %.0f Hz, want -3 dB", db, edge)
		}
	}
}
