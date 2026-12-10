package noise

import (
	"sort"
	"testing"
)

// dustTickPeaks returns the peak of every tick of a Dust at Care care and Weibull scale scale, run alone with Cluster 0 (ticks far apart), the
// level cap off.
func dustTickPeaks(care, scale float64, ticks int) []float64 {
	d := NewDust(sr, 1, 2, care, scale) // 2 /s: ticks never overlap
	l, r := make([]int32, 1), make([]int32, 1)
	var peaks []float64
	cur, last := 0.0, d.Events()
	for len(peaks) < ticks+1 {
		l[0], r[0] = 0, 0
		d.Process(l, r)
		if k := d.Events(); k != last {
			peaks = append(peaks, cur)
			cur, last = 0, k
		}
		cur = max(cur, float64(abs32(l[0])), float64(abs32(r[0])))
	}
	return peaks[1:]
}

// The tick peaks follow the Weibull of the Care step, not a flattened version of it: p90/median is about 1.82 to 1.9 at Care 2 and the
// loudest tick is at least 3x the median, at every scale where the severity itself (scale x Weibull, at most 32,767) does not saturate.
// The stereo gain reaches 1.25 x the severity, 40,958, and (y>>2)*gain stays under 2^31 (dust.go), so nothing clamps it.
func TestDustTickPeaksAreNotFlattenedByTheIntegerPath(t *testing.T) {
	for _, scale := range []float64{0.037, 0.2, 0.3} {
		pk := dustTickPeaks(2, scale, 3000)
		sort.Float64s(pk)
		med, p90, mx := pk[len(pk)/2], pk[len(pk)*9/10], pk[len(pk)-1]
		t.Logf("scale %.3f: %d ticks, p90/median %.2f, max/median %.2f", scale, len(pk), p90/med, mx/med)
		if p90/med < 1.7 || p90/med > 2.1 || mx/med < 3 {
			t.Errorf("scale %.3f: p90/median %.2f (want 1.7 to 2.1), max/median %.2f (want 3 or more)", scale, p90/med, mx/med)
		}
	}
}
