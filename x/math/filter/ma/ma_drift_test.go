package ma

import (
	"math"
	"math/rand"
	"testing"
)

// The window average is the mean of the last min(count, size) samples. Reference: that mean, in float64, summed afresh.
func windowMean(w []float32) float64 {
	var s float64
	for _, v := range w {
		s += float64(v)
	}
	return s / float64(len(w))
}

// A large sample that has left the window must leave nothing behind. A running float32 sum that only adds the new and
// subtracts the old keeps the rounding of the large value for ever: after a 1e8 spike (a float32 step of 8) a window of
// ones averaged to something else than 1, for as long as the filter ran.
func TestAverageForgetsASpikeExactly(t *testing.T) {
	defer deadline(t)()
	for _, size := range []int{4, 8, 64, 1024} {
		f := New(size)
		for i := 0; i < size; i++ {
			f.Process(1)
		}
		f.Process(1e8 + 8*float32(size)) // a spike, and a rounding of the sum at 8-unit steps
		for i := 0; i < size-1; i++ {
			f.Process(1)
		}
		for i := 0; i < 3*size; i++ {
			if got := f.Process(1); got != 1 {
				t.Fatalf("size %d: %d samples after the spike left, the average of a window of ones is %v, want 1", size, i+1, got)
			}
		}
	}
}

// Over a long run of noisy samples on an offset the running sum must follow the window's own mean, with no
// accumulation: the error at the end of a run of 2e6 samples stays within a few float32 steps of the result.
func TestAverageDoesNotDriftOverALongRun(t *testing.T) {
	defer deadline(t)()
	const size, n = 8, 2000000
	f := New(size)
	rng := rand.New(rand.NewSource(1))
	win := make([]float32, size)
	var worst float64
	for i := 0; i < n; i++ {
		x := 1000 + float32(rng.NormFloat64())*10
		got := f.Process(x)
		win[i%size] = x
		if i >= size {
			worst = math.Max(worst, math.Abs(float64(got)-windowMean(win)))
		}
	}
	// the float32 step at 1000 is 6.1e-5: the result rounds to within half a step of the mean
	if worst > 1.5e-4 {
		t.Fatalf("largest deviation from the window's mean over %d samples: %g", n, worst)
	}
}
