package savgol

import (
	"math"
	"testing"
)

// The coefficients of the classic tables (Savitzky & Golay 1964, Table I, smoothing, central point), as integers over a
// common normaliser.
func TestCoefficientsMatchTheClassicTables(t *testing.T) {
	for _, tc := range []struct {
		w, p int
		num  []float64
		den  float64
	}{
		{5, 2, []float64{-3, 12, 17, 12, -3}, 35},
		{5, 3, []float64{-3, 12, 17, 12, -3}, 35},
		{7, 2, []float64{-2, 3, 6, 7, 6, 3, -2}, 21},
		{9, 4, []float64{15, -55, 30, 135, 179, 135, 30, -55, 15}, 429},
		{5, 0, []float64{1, 1, 1, 1, 1}, 5},
	} {
		c := New(tc.w, tc.p).coefficients
		for i := range c {
			if want := tc.num[i] / tc.den; math.Abs(float64(c[i])-want) > 2e-4 {
				t.Errorf("window %d order %d: coefficient %d is %v, table %v", tc.w, tc.p, i, c[i], want)
			}
		}
	}
}

// A signal that is a polynomial of degree at most the filter's order passes unchanged, delayed by half a window: the output
// for sample n is the signal at n - windowSize/2, once the window is full (the first windowSize-1 samples come back as they were).
func TestPolynomialPassesUnchangedDelayedByHalfAWindow(t *testing.T) {
	for _, tc := range []struct{ w, p int }{{5, 2}, {7, 2}, {7, 3}, {9, 4}, {11, 2}} {
		f := New(tc.w, tc.p)
		sig := func(n int) float64 { x := float64(n) / 10; return 1 + 0.5*x - 0.3*x*x + 0.05*x*x*x }
		if tc.p < 3 {
			sig = func(n int) float64 { x := float64(n) / 10; return 1 + 0.5*x - 0.3*x*x }
		}
		for n := 0; n < 60; n++ {
			got := float64(f.Process(float32(sig(n))))
			want := sig(n)
			if n >= tc.w-1 {
				want = sig(n - tc.w/2)
			}
			if math.Abs(got-want) > 2e-3 {
				t.Fatalf("window %d order %d sample %d: got %v, want %v", tc.w, tc.p, n, got, want)
			}
		}
	}
}

// Smoothing: the filter's output on noise around a straight line stays near the line, as the reference least-squares fit of
// the window gives (the mean of a constant window is the constant).
func TestConstantInputGivesTheConstantAtEverySamplePosition(t *testing.T) {
	f := New(7, 2)
	for n := 0; n < 40; n++ {
		if got := f.Process(3.25); math.Abs(float64(got)-3.25) > 1e-4 {
			t.Fatalf("sample %d: %v", n, got)
		}
	}
}
