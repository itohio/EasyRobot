package median

import (
	"math/rand"
	"sort"
	"testing"
)

func refMedian(window []float32) float32 {
	s := append([]float32(nil), window...)
	sort.Slice(s, func(i, j int) bool { return s[i] < s[j] })
	return s[len(s)/2]
}

// Once the window is full every output is the median of the last windowSize samples: a lone spike never gets through, at any
// position in the circular buffer (the output of a sample landing in the first slots was the raw sample).
func TestMedianOfTheLastWindowSamples(t *testing.T) {
	r := rand.New(rand.NewSource(43))
	for _, w := range []int{3, 5, 7, 9} {
		f := New(w)
		var seen []float32
		for n := 0; n < 200; n++ {
			x := float32(r.NormFloat64())
			if r.Intn(7) == 0 {
				x *= 100 // spikes
			}
			seen = append(seen, x)
			got := f.Process(x)
			if n >= w-1 {
				if want := refMedian(seen[n-w+1:]); got != want {
					t.Fatalf("window %d sample %d: got %v, median of the last %d is %v", w, n, got, w, want)
				}
			}
		}
	}
}

// While the window fills, the first windowSize/2 samples come back unfiltered (the documented warm-up) and after that the
// median is of the samples seen, not of those and the zeros the buffer starts with.
func TestMedianWarmUpIgnoresTheEmptyBuffer(t *testing.T) {
	f := New(7)
	in := []float32{10, 11, 12, 13, 14, 15}
	for n, x := range in {
		got := f.Process(x)
		want := x
		if n >= 3 { // windowSize/2 = 3
			want = refMedian(in[:n+1])
		}
		if got != want {
			t.Fatalf("sample %d: got %v, want %v", n, got, want)
		}
	}
}

// Process allocates nothing once the filter is built.
func TestMedianProcessAllocatesNothing(t *testing.T) {
	f := New(9)
	for i := 0; i < 20; i++ {
		f.Process(float32(i))
	}
	x := float32(0)
	if n := testing.AllocsPerRun(100, func() { x++; f.Process(x) }); n != 0 {
		t.Fatalf("Process allocates %v times", n)
	}
}
