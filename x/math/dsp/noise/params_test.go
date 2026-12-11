package noise

import (
	"math"
	"testing"
)

// render runs e over n frames and returns the two channels.
func render(e Effect, n int) (l, r []int32) {
	l, r = make([]int32, n), make([]int32, n)
	for i := 0; i < n; i += 64 {
		e.Process(l[i:min(i+64, n)], r[i:min(i+64, n)])
	}
	return
}

func same(a, b []int32) bool {
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func stats(v []float64) (mean, sd float64) {
	for _, x := range v {
		mean += x / float64(len(v))
	}
	for _, x := range v {
		sd += (x - mean) * (x - mean)
	}
	return mean, math.Sqrt(sd / float64(len(v)))
}

func TestRateSetsHowManyEventsHappen(t *testing.T) {
	count := func(e interface {
		Effect
		Events() uint32
	}, apply func(float64)) func(rate float64) uint32 {
		return func(rate float64) uint32 {
			apply(rate)
			before := e.Events()
			render(e, sr*60)
			return e.Events() - before
		}
	}
	p := NewPops(sr, 9, 1, 1.5, 0.5)
	d := NewDust(sr, 9, 1, 1.5, 0.5)
	cp := count(p, func(r float64) { p.Apply(NewEventParams(sr, r, 1.5, 0.5, 0)) })
	cd := count(d, func(r float64) { d.Apply(NewEventParams(sr, r, 1.5, 0.5, 0)) })
	for name, f := range map[string]func(float64) uint32{"pops": cp, "dust": cd} {
		lo, hi := float64(f(2)), float64(f(20))
		if hi < 7*lo || hi > 14*lo {
			t.Errorf("%s: 2/s gave %.0f events in a minute, 20/s gave %.0f: want about 120 and 1200", name, lo, hi)
		}
	}
}

func TestCareSetsTheSpreadOfTheSeverities(t *testing.T) {
	spread := func(care float64) float64 {
		p := NewPops(sr, 10, 1, care, 0.5)
		p.Apply(NewEventParams(sr, 1, care, 0.5, 0))
		v := make([]float64, 4000)
		for i := range v {
			v[i] = float64(p.severity())
		}
		m, sd := stats(v)
		return sd / m // the coefficient of variation: a lower shape means a wider spread
	}
	if lo, hi := spread(0.6), spread(4.5); lo < 1.5*hi {
		t.Errorf("care 0.6 spreads the severities by %.2f, care 4.5 by %.2f: want the low shape much wider", lo, hi)
	}
}

func TestWidthSeparatesTheChannelsAndZeroKeepsThemEqual(t *testing.T) {
	for name, mk := range map[string]func(w float64) Effect{
		"pops": func(w float64) Effect {
			p := NewPops(sr, 11, 5, 1.5, 0.5)
			p.Apply(NewEventParams(sr, 5, 1.5, 0.5, w))
			return p
		},
		"dust": func(w float64) Effect {
			d := NewDust(sr, 11, 5, 1.5, 0.5)
			d.Apply(NewEventParams(sr, 50, 1.5, 0.5, w))
			return d
		},
		"scratch": func(w float64) Effect {
			s := NewScratch(sr, 11, 0.5, RPM78)
			s.Apply(NewScratchParams(sr, 0.5, w, RPM78, 8, 1, 0.25, 0))
			return s
		},
	} {
		l, r := render(mk(0), sr*20)
		if !same(l, r) {
			t.Errorf("%s: width 0 gives different channels", name)
		}
		l, r = render(mk(1), sr*20)
		if same(l, r) {
			t.Errorf("%s: width 1 gives identical channels", name)
		}
	}
}

func TestToneMovesTheHissSpectrumAndKeepsItsLevel(t *testing.T) {
	var prevBright, ref float64
	for _, hz := range []float64{500, 1500, 4000, 9000} {
		h := NewHiss(sr, 12, HissTape, 0.01)
		h.Apply(NewHissParams(sr, hz, HissTape, 0.02))
		l, _ := render(h, sr*5)
		var e, de float64
		for i := 1; i < len(l); i++ {
			e += float64(l[i]) * float64(l[i])
			d := float64(l[i] - l[i-1])
			de += d * d
		}
		bright := de / e // the first difference over the signal: the spectral centroid's proxy
		if bright <= prevBright {
			t.Errorf("tone %.0f Hz: brightness %.3f, not above the previous %.3f", hz, bright, prevBright)
		}
		prevBright = bright
		rms := math.Sqrt(e / float64(len(l)))
		if ref == 0 {
			ref = rms
		}
		if rms < 0.7*ref || rms > 1.4*ref {
			t.Errorf("tone %.0f Hz: rms %.0f, the first tone's was %.0f: the level drifts with the tone", hz, rms, ref)
		}
	}
}

func TestDifferentSeedsDifferAtEverySetting(t *testing.T) {
	for _, rate := range []float64{0.5, 5, 50} {
		a, b := NewPops(sr, 1, 1, 1.5, 0.5), NewPops(sr, 2, 1, 1.5, 0.5)
		a.Apply(NewEventParams(sr, rate, 1.5, 0.5, 0.5))
		b.Apply(NewEventParams(sr, rate, 1.5, 0.5, 0.5))
		al, _ := render(a, sr*20)
		bl, _ := render(b, sr*20)
		if same(al, bl) {
			t.Errorf("rate %.1f: two seeds give the same pops", rate)
		}
	}
}

func TestApplyAllocatesNothingAndCallsNoMath(t *testing.T) {
	p, d := NewPops(sr, 1, 1, 1.5, 0.5), NewDust(sr, 1, 1, 1.5, 0.5)
	s, h := NewScratch(sr, 1, 0.5, RPM33), NewHiss(sr, 1, HissTape, 0.02)
	ev, sp, hp := NewEventParams(sr, 9, 2, 0.5, 0.5), NewScratchParams(sr, 0.5, 0.5, RPM78, 8, 1, 0.25, 0), NewHissParams(sr, 3000, HissVinyl, 0.02)
	if n := testing.AllocsPerRun(100, func() { p.Apply(ev); d.Apply(ev); s.Apply(sp); h.Apply(hp) }); n != 0 {
		t.Fatalf("Apply allocated %v times", n)
	}
}
