package noise

import (
	"math"
	"sort"
	"testing"
)

// tickCentroid is lofi-fw's an.py measure (DUST-1/an.py): the tick through a 2nd-order Butterworth high-pass at 500 Hz, 5 ms from 0.3 ms
// before the tick, a Hann window, a 1024-point power spectrum, and its power-weighted mean frequency above 200 Hz, in Hz.
func tickCentroid(x []float64) float64 {
	const n, pre, win = 1024, 13, 240 // 0.3 ms and 5 ms at 48 kHz
	k := math.Tan(math.Pi * 500 / sr)
	q := math.Sqrt2
	b0 := 1 / (1 + q*k + k*k)
	b1, b2 := -2*b0, b0
	a1, a2 := 2*(k*k-1)*b0, (1-q*k+k*k)*b0
	y := make([]float64, pre+len(x))
	var x1, x2, y1, y2 float64
	for i := range y {
		v := 0.0
		if i >= pre {
			v = x[i-pre]
		}
		y[i] = b0*v + b1*x1 + b2*x2 - a1*y1 - a2*y2
		x1, x2, y1, y2 = v, x1, y[i], y1
	}
	var num, den float64
	for k := 1; k <= n/2; k++ {
		f := float64(k) * sr / n
		if f < 200 {
			continue
		}
		var re, im float64
		for i := 0; i < win && i < len(y); i++ {
			v := y[i] * (0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(win-1)))
			a := 2 * math.Pi * float64(k*i) / n
			re += v * math.Cos(a)
			im -= v * math.Sin(a)
		}
		p := re*re + im*im
		num += p * f
		den += p
	}
	return num / den
}

// onePole is the magnitude response at f of the brightness filter at setting b.
func onePole(b int, f float64) float64 {
	a := float64(dustToneA[b]) / 32768
	w := 2 * math.Pi * f / sr
	return math.Hypot(a, 0) / math.Hypot(1-(1-a)*math.Cos(w), (1-a)*math.Sin(w))
}

func medianCentroid(b int) (float64, []float64) {
	var c []float64
	for seed := uint32(1); seed <= 4; seed++ {
		for _, x := range dustTicksAt(seed, 12, b) {
			c = append(c, tickCentroid(x))
		}
	}
	sort.Float64s(c)
	return c[len(c)/2], c
}

// Brightness 0 is dull (median centroid 3 kHz, within 0.5 kHz) and DustBrightnessMax is Logic-bright (6 to 9 kHz by this measure; 7.5 kHz
// by an.py on a render of the pedal's mix), a new Dust is at the bright end, and the centroid never falls as the setting rises. At each
// end a tick is still a flat, short click: the spectrum has no peak over the brightness filter's own response, which is divided out, since
// a plain low-pass slope is no resonance but would show as 12.7 dB over the median at 0. (The filter is one pole: monotone.)
func TestDustBrightnessRunsDullToBrightAndStaysAClick(t *testing.T) {
	if got := NewDust(sr, 1, 2, 2, 0.3).brightness; got != DustBrightnessMax || DustBrightnessDefault != DustBrightnessMax {
		t.Errorf("a new Dust is at brightness %d, want the bright end %d", got, DustBrightnessMax)
	}
	prev := 0.0
	for _, c := range []struct {
		b      int
		lo, hi float64
	}{{0, 2500, 3500}, {DustBrightnessMax, 6000, 9000}} {
		med, _ := medianCentroid(c.b)
		t.Logf("brightness %d: median centroid %.0f Hz", c.b, med)
		if med < c.lo || med > c.hi {
			t.Errorf("brightness %d: median centroid %.0f Hz, want %.0f to %.0f", c.b, med, c.lo, c.hi)
		}
		worstDB, worstMS := 0.0, 0.0
		for seed := uint32(1); seed <= 4; seed++ {
			for _, x := range dustTicksAt(seed, 12, c.b) {
				worstDB, worstMS = math.Max(worstDB, peakOverMedianDB(x, func(f float64) float64 { return onePole(c.b, f) })), math.Max(worstMS, tickLength(x))
			}
		}
		t.Logf("brightness %d: worst of 48 ticks: peak over median %.1f dB, length %.2f ms", c.b, worstDB, worstMS)
		if worstDB > 10 || worstMS > 0.7 {
			t.Errorf("brightness %d: peak over median %.1f dB (max 10), length %.2f ms (max 0.7)", c.b, worstDB, worstMS)
		}
	}
	// monotone: each step is no duller than the last (medians, 2 % slack for the ticks' own spread)
	for b := 0; b <= DustBrightnessMax; b++ {
		med, _ := medianCentroid(b)
		if med < prev*0.98 {
			t.Errorf("brightness %d: median centroid %.0f Hz is under brightness %d's %.0f Hz", b, med, b-1, prev)
		}
		prev = med
	}
}
