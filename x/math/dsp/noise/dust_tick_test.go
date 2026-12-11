package noise

import (
	"math"
	"sort"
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

// tickMeasures are lofi-fw's an.py measures (the DUST-1 evidence, an.py) of one tick: the tick through a 2nd-order Butterworth
// high-pass at 500 Hz, its first 5 ms from 0.3 ms before it, a Hann window, a 1024-point power spectrum.
type tickMeasures struct {
	centroid float64 // power-weighted mean frequency above 200 Hz, Hz
	over8k   float64 // share of the power above 8 kHz
	ring     float64 // the strongest peak of the 5-bin smoothed spectrum over the median of the spectrum, 0.3 to 8 kHz, dB
	lengthMS float64 // from the peak of the 0.25 ms RMS envelope to where it is under a tenth (-20 dB), ms
}

func measureTick(x []float64) tickMeasures {
	const n, pre, win = 1024, 13, 240 // 0.3 ms and 5 ms at 48 kHz
	k := math.Tan(math.Pi * 500 / sr)
	q := math.Sqrt2
	b0 := 1 / (1 + q*k + k*k)
	b1, b2 := -2*b0, b0
	a1, a2 := 2*(k*k-1)*b0, (1-q*k+k*k)*b0
	y := make([]float64, win)
	var x1, x2, y1, y2 float64
	for i := range y {
		v := 0.0
		if i >= pre && i-pre < len(x) {
			v = x[i-pre]
		}
		y[i] = b0*v + b1*x1 + b2*x2 - a1*y1 - a2*y2
		x1, x2, y1, y2 = v, x1, y[i], y1
	}
	power := make([]float64, n/2+1)
	for k := range power {
		var re, im float64
		for i, v := range y {
			v *= 0.5 - 0.5*math.Cos(2*math.Pi*float64(i)/float64(win-1))
			a := 2 * math.Pi * float64(k*i) / n
			re += v * math.Cos(a)
			im -= v * math.Sin(a)
		}
		power[k] = re*re + im*im
	}
	var m tickMeasures
	var num, den, total, high float64
	var band, smooth []float64
	for k, p := range power {
		f := float64(k) * sr / n
		total += p
		if f > 8000 {
			high += p
		}
		if f >= 200 {
			num += p * f
			den += p
		}
		if f >= 300 && f <= 8000 {
			band = append(band, p)
			var s float64
			for j := k - 2; j <= k+2; j++ { // 5-bin mean, zero outside the spectrum like numpy's "same" convolution
				if j >= 0 && j < len(power) {
					s += power[j] / 5
				}
			}
			smooth = append(smooth, s)
		}
	}
	m.centroid, m.over8k = num/den, high/total
	pk := 0.0
	for _, s := range smooth {
		pk = math.Max(pk, s)
	}
	m.ring = 10 * math.Log10(pk/median(band))
	env := make([]float64, win) // RMS over 0.25 ms (12 samples), centred, as numpy's convolve(..., "same")
	const kk = 12
	for i := range env {
		var s float64
		for j := i - kk/2 + 1; j <= i+kk/2; j++ {
			if j >= 0 && j < win {
				s += y[j] * y[j]
			}
		}
		env[i] = math.Sqrt(s / kk)
	}
	p := 0
	for i, e := range env {
		if e > env[p] {
			p = i
		}
	}
	end := win - p
	for i := p; i < win; i++ {
		if env[i] < 0.1*env[p] {
			end = i - p
			break
		}
	}
	m.lengthMS = float64(end) / sr * 1000
	return m
}

func median(v []float64) float64 {
	s := append([]float64(nil), v...)
	sort.Float64s(s)
	return s[len(s)/2]
}

// tickStats are the p50 of each measure over 48 ticks (4 seeds of 12) at a brightness.
func tickStats(brightness int) tickMeasures {
	var c, o, r, l []float64
	for seed := uint32(1); seed <= 4; seed++ {
		for _, x := range dustTicksAt(seed, 12, brightness) {
			m := measureTick(x)
			c, o, r, l = append(c, m.centroid), append(o, m.over8k), append(r, m.ring), append(l, m.lengthMS)
		}
	}
	return tickMeasures{median(c), median(o), median(r), median(l)}
}

// A dust tick is a click, not a ring: by the agreed measure (lofi-fw's, above) the median ring is at most 10 dB, 0.3 to 8 kHz, and the
// median length to -20 dB at most 0.7 ms, in the middle and at the default. TONE 0 is the worn record behind a 12 to 18 dB an octave low-pass: its
// ring is the slope's, reported and not barred (TestDustToneZeroIsADullWornRecord holds its centroid and its high band).
func TestADustTickIsBroadbandAndShort(t *testing.T) {
	const maxRingDB, maxLengthMS = 10.0, 0.7
	for _, b := range []int{0, DustBrightnessMax / 2, DustBrightnessDefault} {
		m := tickStats(b)
		t.Logf("brightness %d: median ring %.1f dB, length %.2f ms, centroid %.0f Hz, %.0f %% above 8 kHz", b, m.ring, m.lengthMS, m.centroid, 100*m.over8k)
		if b == 0 {
			continue
		}
		if m.ring > maxRingDB {
			t.Errorf("brightness %d: median ring %.1f dB, want at most %.0f dB", b, m.ring, maxRingDB)
		}
		if m.lengthMS > maxLengthMS {
			t.Errorf("brightness %d: median length %.2f ms, want at most %.1f ms", b, m.lengthMS, maxLengthMS)
		}
	}
}
