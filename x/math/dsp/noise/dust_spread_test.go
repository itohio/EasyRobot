package noise

import (
	"math"
	"sort"
	"testing"
)

// The dust ticks differ from each other: the spectral centroid of the 5 ms after each tick (the spec's "per-tick spread") has a standard
// deviation of at least 0.2 of its mean and a 90th over 10th percentile of at least 1.7. It is the behaviour the spec asks for, not a
// number inside the effect: whatever varies the ticks (their pitch, their noise share, their bank) is free to change.
func TestDustTicksSpreadTheirSpectralCentroid(t *testing.T) {
	d := NewDust(sr, 91, 2, 2, 0.3) // 2 /s: the ticks never overlap
	const win = sr / 200            // 5 ms
	var centroids []float64
	l, r := make([]int32, 1), make([]int32, 1)
	last := d.Events()
	var cur []float64
	flush := func() {
		if len(cur) == win {
			centroids = append(centroids, centroid(cur))
		}
		cur = nil
	}
	for len(centroids) < 500 {
		l[0], r[0] = 0, 0
		d.Process(l, r)
		if k := d.Events(); k != last {
			flush()
			last = k
		}
		if len(cur) < win && (len(cur) > 0 || last != 0) {
			cur = append(cur, float64(l[0]))
		}
	}
	var m, sd float64
	for _, c := range centroids {
		m += c / float64(len(centroids))
	}
	for _, c := range centroids {
		sd += (c - m) * (c - m) / float64(len(centroids))
	}
	sd = math.Sqrt(sd)
	sort.Float64s(centroids)
	p10, p90 := centroids[len(centroids)/10], centroids[len(centroids)*9/10]
	t.Logf("%d ticks: centroid mean %.0f Hz, sd/mean %.2f, p90/p10 %.2f", len(centroids), m, sd/m, p90/p10)
	if sd/m < 0.2 || p90/p10 < 1.7 {
		t.Errorf("sd/mean %.2f (want 0.2 or more), p90/p10 %.2f (want 1.7 or more): the ticks sound alike", sd/m, p90/p10)
	}
}

// centroid is the spectral centroid, in Hz, of x between 200 Hz and 10 kHz (a direct DFT: 5 ms is 240 samples).
func centroid(x []float64) float64 {
	var num, den float64
	for f := 200.0; f <= 10000; f += 100 {
		var re, im float64
		for n, v := range x {
			a := 2 * math.Pi * f * float64(n) / sr
			re += v * math.Cos(a)
			im -= v * math.Sin(a)
		}
		p := re*re + im*im
		num += f * p
		den += p
	}
	if den == 0 {
		return 0
	}
	return num / den
}
