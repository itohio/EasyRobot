package gaussian

import (
	"math"
	"testing"
)

// Reference: a normalised Gaussian kernel exp(-x^2/(2 sigma^2)) over windowSize taps centred on the middle of the window.
// Fed an impulse the filter returns the kernel, with the impulse at tap k showing up when it is k samples old; a ramp passes
// unchanged (the kernel is symmetric and normalised), delayed by half a window, once the window is full.
func TestImpulseResponseIsTheGaussianKernel(t *testing.T) {
	const sigma, w = 1.3, 9
	f := New(sigma, w)
	var kernel [w]float64
	var sum float64
	for i := range kernel {
		x := float64(i - w/2)
		kernel[i] = math.Exp(-x * x / (2 * sigma * sigma))
		sum += kernel[i]
	}
	for i := range kernel {
		kernel[i] /= sum
	}
	// 20 zeros fill the window, then an impulse, then zeros: output k samples after the impulse is the tap at (w-1-k)
	for n := 0; n < w; n++ {
		f.Process(0)
	}
	var got []float32
	got = append(got, f.Process(1))
	for n := 1; n < w; n++ {
		got = append(got, f.Process(0))
	}
	for k := range got {
		if want := kernel[w-1-k]; math.Abs(float64(got[k])-want) > 1e-5 {
			t.Fatalf("%d samples after the impulse: %v, kernel tap %v", k, got[k], want)
		}
	}
}

func TestRampPassesDelayedByHalfAWindow(t *testing.T) {
	for _, w := range []int{5, 9, 15} {
		f := New(2, w)
		for n := 0; n < 50; n++ {
			got := float64(f.Process(float32(3*n + 1)))
			want := float64(3*n + 1)
			if n >= w-1 {
				want = float64(3*(n-w/2) + 1)
			}
			if math.Abs(got-want) > 1e-3 {
				t.Fatalf("window %d sample %d: got %v, want %v", w, n, got, want)
			}
		}
	}
}
