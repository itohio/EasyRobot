package noise

import (
	"math"
	"sort"
	"testing"
)

// crackMeter is the spec's pops-crack measure: for every event of a Pops at balance bal and Weibull scale scale, run alone over silence,
// the peak of the signal above 1.5 kHz (a one-pole high-pass) in the first 10 ms divided by the peak of the event in the same 10 ms.
// It returns the share of events with a ratio of at least 0.2 and the median ratio.
func crackMeter(bal int, scale float64) (share, median float64, n int) {
	p := NewPops(sr, 12, 3, 1.5, scale)
	p.SetBalance(bal)
	l, r := make([]int32, 1), make([]int32, 1)
	var x []float64
	var starts []int
	last := p.Events()
	for i := 0; i < 300*sr; i++ {
		l[0], r[0] = 0, 0
		p.Process(l, r)
		x = append(x, float64(l[0]))
		if k := p.Events(); k != last {
			starts = append(starts, i)
			last = k
		}
	}
	a := 1 - math.Exp(-2*math.Pi*1500/sr)
	var lp float64
	hp := make([]float64, len(x))
	for i, v := range x {
		lp += (v - lp) * a
		hp[i] = v - lp
	}
	var rs []float64
	for _, s := range starts {
		if s+480 > len(x) {
			continue
		}
		var pk, hk float64
		for i := s; i < s+480; i++ {
			pk = math.Max(pk, math.Abs(x[i]))
			hk = math.Max(hk, math.Abs(hp[i]))
		}
		if pk > 0 {
			rs = append(rs, hk/pk)
		}
	}
	sort.Float64s(rs)
	with := 0
	for _, q := range rs {
		if q >= 0.2 {
			with++
		}
	}
	return float64(with) / float64(len(rs)), rs[len(rs)/2], len(rs)
}

// The crack share must not depend on how loud the pops are scaled: the pedal's pops scale is 0.4 (play.popsScale), the first design's 0.8.
func TestCrackShareAtTheDefaultBalanceDoesNotDependOnThePopsScale(t *testing.T) {
	for _, scale := range []float64{0.2, 0.4, 0.8, 1} {
		share, med, n := crackMeter(PopBalanceDefault, scale)
		t.Logf("scale %.1f, Crack %d: %d events, %.0f %% with a high-band ratio of 0.2 or more, median %.2f", scale, PopBalanceDefault, n, 100*share, med)
		if share < 0.8 || med < 0.5 {
			t.Errorf("scale %.1f: %.0f %% of events with ratio >= 0.2 (want 80 %%), median %.2f (want 0.5)", scale, 100*share, med)
		}
	}
	if share, _, _ := crackMeter(0, 0.4); share > 0.25 {
		t.Errorf("Crack 0: %.0f %% of events have a crack-sized high band, want at most 25 %%", 100*share)
	}
	if share, _, _ := crackMeter(PopBalanceMax, 0.4); share < 0.95 {
		t.Errorf("Crack 10: %.0f %% of events, want at least 95 %%", 100*share)
	}
}
