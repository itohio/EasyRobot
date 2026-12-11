package noise

import (
	"math"
	"testing"
)

// dustTicks returns the first n ticks of a Dust run alone (2 /s, so they never overlap) as the left channel's output from the tick's first
// sample, 512 samples each.
func dustTicks(seed uint32, n int) [][]float64 { return dustTicksAt(seed, n, DustBrightnessDefault) }

// dustTicksAt is dustTicks at a Brightness setting.
func dustTicksAt(seed uint32, n, brightness int) [][]float64 {
	d := NewDust(sr, seed, 2, 2, 0.3)
	d.SetBrightness(brightness)
	l, r := make([]int32, 1), make([]int32, 1)
	var ticks [][]float64
	var cur []float64
	for last := d.Events(); len(ticks) < n; {
		l[0], r[0] = 0, 0
		d.Process(l, r)
		if k := d.Events(); k != last {
			if cur != nil {
				ticks = append(ticks, cur)
			}
			cur, last = make([]float64, 0, 512), k
		}
		if cur != nil && len(cur) < 512 {
			cur = append(cur, float64(l[0]))
		}
		if cur != nil && len(cur) == 512 && len(ticks) < n {
			ticks = append(ticks, cur)
			cur = nil
		}
	}
	return ticks
}

// peakOverMedianDB is the highest magnitude of x's spectrum over its median, in dB, over 1 kHz to 20 kHz (x zero-padded to 512 points;
// below 1 kHz is left out: a click's energy there is a sliver). flat(f) is a smooth response to divide out first (nil: none).
func peakOverMedianDB(x []float64, flat func(f float64) float64) float64 {
	const n = 512
	var mag []float64
	for k := 1; k < n/2; k++ {
		f := float64(k) * sr / n
		if f < 1000 || f > 20000 {
			continue
		}
		var re, im float64
		for i, v := range x {
			a := 2 * math.Pi * float64(k*i) / n
			re += v * math.Cos(a)
			im -= v * math.Sin(a)
		}
		m := math.Hypot(re, im)
		if flat != nil {
			m /= flat(f)
		}
		mag = append(mag, m)
	}
	pk, med := 0.0, median(mag)
	for _, m := range mag {
		pk = math.Max(pk, m)
	}
	return 20 * math.Log10(pk/med)
}

func median(v []float64) float64 {
	s := append([]float64(nil), v...)
	for i := 1; i < len(s); i++ { // insertion sort: a few hundred values
		for j := i; j > 0 && s[j] < s[j-1]; j-- {
			s[j], s[j-1] = s[j-1], s[j]
		}
	}
	return s[len(s)/2]
}

// tickLength is the time, in ms, after which nothing in x is above -40 dB of its peak.
func tickLength(x []float64) float64 {
	pk := 0.0
	for _, v := range x {
		pk = math.Max(pk, math.Abs(v))
	}
	last := 0
	for i, v := range x {
		if math.Abs(v) > pk*0.01 {
			last = i
		}
	}
	return float64(last+1) / sr * 1000
}

// A dust tick is a click, not a ring: no resonance (the highest bin of its spectrum is at most 10 dB over the median) and over, by 0.7 ms,
// its envelope is 40 dB under its peak.
func TestADustTickIsBroadbandAndShort(t *testing.T) {
	const maxPeakOverMedianDB, maxLengthMS = 10.0, 0.7
	worstDB, worstMS := 0.0, 0.0
	for seed := uint32(1); seed <= 4; seed++ {
		for i, x := range dustTicks(seed, 12) {
			db, ms := peakOverMedianDB(x, nil), tickLength(x)
			worstDB, worstMS = math.Max(worstDB, db), math.Max(worstMS, ms)
			if db > maxPeakOverMedianDB {
				t.Errorf("seed %d tick %d: spectrum peak is %.1f dB over its median, want at most %.0f dB (a resonance)", seed, i, db, maxPeakOverMedianDB)
			}
			if ms > maxLengthMS {
				t.Errorf("seed %d tick %d: lasts %.2f ms above -40 dB of its peak, want at most %.1f ms", seed, i, ms, maxLengthMS)
			}
		}
	}
	t.Logf("worst of 48 ticks: peak over median %.1f dB, length %.2f ms", worstDB, worstMS)
}
