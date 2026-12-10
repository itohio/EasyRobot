package noise

import (
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"testing"
)

// vinylTail is the upper tail of the click-peak distribution of real vinyl noise, as 99 percentiles (1 to 99) of the peaks of the clicks
// above their own p90, divided by that p90. Source: Apple's "Vinyl Noise 1", "Vinyl Noise 3" and "Vinyl Noise 7 Long" (Logic Pro Alchemy
// samples, 44.1 kHz mono, 27 s), clicks found as 2nd-order 500 Hz high-passed peaks above 10x the robust noise sigma (MAD), 3 ms apart,
// pooled: 109 clicks in the tail. (A tail ratio does not depend on where the detection threshold sits, the whole distribution does.)
// The script is docs/vinyl-click-stats.py in lofi-pedal.
func vinylTail(t *testing.T) []float64 {
	b, err := os.ReadFile("testdata/vinyl_click_tail_quantiles.txt")
	if err != nil {
		t.Fatal(err)
	}
	var q []float64
	for _, f := range strings.Fields(string(b)) {
		v, err := strconv.ParseFloat(f, 64)
		if err != nil {
			t.Fatal(err)
		}
		q = append(q, v)
	}
	if len(q) != 99 {
		t.Fatalf("%d quantiles, want 99", len(q))
	}
	return q
}

// tailKS is the Kolmogorov-Smirnov distance between the generator's tick peaks above their own p90 (over that p90) and the real tail.
func tailKS(peaks []float64, q []float64) float64 {
	sort.Float64s(peaks)
	p90 := peaks[len(peaks)*9/10]
	var tail []float64
	for _, p := range peaks {
		if p > p90 {
			tail = append(tail, p/p90)
		}
	}
	cdf := func(x float64) float64 { // piecewise linear through the source's percentiles
		i := sort.SearchFloat64s(q, x)
		switch {
		case i == 0:
			return 0
		case i == len(q):
			return 1
		}
		return (float64(i) + (x-q[i-1])/(q[i]-q[i-1])) / 100
	}
	var d float64
	for i, x := range tail {
		c := cdf(x)
		d = math.Max(d, math.Max(math.Abs(c-float64(i)/float64(len(tail))), math.Abs(c-float64(i+1)/float64(len(tail)))))
	}
	return d
}

// The dust's default Care (the pedal's step 2, Weibull k 0.8) has the click-peak tail of real vinyl; the old k 2 does not (KS 0.4).
// 0.153 is the 5 % critical value for 109 real clicks against 300 generated ones.
func TestDustTickTailMatchesRealVinylAtTheDefaultCare(t *testing.T) {
	q := vinylTail(t)
	const limit = 0.153
	for _, c := range []struct {
		k    float64
		want bool
	}{{0.8, true}, {2, false}, {1.5, false}} {
		ks := tailKS(dustTickPeaks(c.k, 0.0055, 3000), q)
		t.Logf("Care k %.1f: tail KS %.3f against real vinyl (limit %.3f)", c.k, ks, limit)
		if (ks <= limit) != c.want {
			t.Errorf("Care k %.1f: KS %.3f, want it %s the limit %.3f", c.k, ks, map[bool]string{true: "within", false: "over"}[c.want], limit)
		}
	}
}
