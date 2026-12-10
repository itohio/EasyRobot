package noise

import "math"

import "testing"

// crossings counts the sign changes of b over [0, n).
func crossings(b []int16, n int) (c int) {
	for i := 1; i < n; i++ {
		if (b[i-1] < 0) != (b[i] < 0) {
			c++
		}
	}
	return c
}

func TestEveryCrackIsBroadbandAndDiesWithin3ms(t *testing.T) {
	// decay: the 0.1 ms RMS envelope is 40 dB under its peak by 3 ms and stays there
	win := GenRate / 10000
	for v := range crackBank {
		var env []float64
		for i := 0; i+win <= crackLen; i += win {
			var s float64
			for _, x := range crackBank[v][i : i+win] {
				s += float64(x) * float64(x)
			}
			env = append(env, math.Sqrt(s/float64(win)))
		}
		var peak float64
		for _, e := range env {
			peak = math.Max(peak, e)
		}
		for k, e := range env {
			if k*win >= GenRate*3/1000 && e > peak*0.01 {
				t.Errorf("crack %d: at %.1f ms the envelope is %.1f dB under its peak, want 40 dB under by 3 ms", v, float64(k*win)/GenRate*1000, 20*math.Log10(peak/e))
				break
			}
		}
	}
	// spectrum: the average over the variants, in third-octave bands from 800 Hz to 8 kHz: no band more than 6 dB above the mean of
	// its two neighbours (no ringing resonance, nothing pitched)
	const nfft = 1024
	power := make([]float64, nfft/2)
	for v := range crackBank {
		for k := range power {
			var re, im float64
			for n, x := range crackBank[v][:crackLen] {
				a := 2 * math.Pi * float64(k) * float64(n) / nfft
				re += float64(x) * math.Cos(a)
				im -= float64(x) * math.Sin(a)
			}
			power[k] += re*re + im*im
		}
	}
	var centres []float64
	for c := 500.0; c < 12000; c *= math.Pow(2, 1.0/3) {
		centres = append(centres, c)
	}
	band := make([]float64, len(centres))
	for i, c := range centres {
		lo, hi := c/math.Pow(2, 1.0/6), c*math.Pow(2, 1.0/6)
		for k, p := range power {
			if f := float64(k) * GenRate / nfft; f >= lo && f < hi {
				band[i] += p
			}
		}
	}
	for i := 1; i+1 < len(centres); i++ {
		if centres[i] < 800 || centres[i] > 8000 {
			continue
		}
		nb := (band[i-1] + band[i+1]) / 2
		if d := 10 * math.Log10(band[i]/nb); d > 6 {
			t.Errorf("the band at %.0f Hz is %.1f dB above its neighbours: a peak, the crack must be broadband", centres[i], d)
		}
	}
}

func TestEveryThumpRingsBetween80And400Hz(t *testing.T) {
	for v := range thumpBank {
		n := popRate / 20 // the first 50 ms
		hz := float64(crossings(thumpBank[v][:], n)) / 2 / (float64(n) / popRate)
		if hz < 50 || hz > 450 {
			t.Errorf("thump %d rings at about %.0f Hz, want about 80 to 400", v, hz)
		}
	}
}

func TestTheCrackShareLeansToCracksAtHigherSeverity(t *testing.T) {
	mean := func(b int) (m float64) {
		for _, s := range mixTab[b] {
			m += float64(s) / 256 / quantiles
		}
		return m
	}
	for b := 1; b < mixBuckets; b++ {
		if mean(b) <= mean(b-1) {
			t.Errorf("class %d leans to cracks no more than class %d (%.2f vs %.2f)", b, b-1, mean(b), mean(b-1))
		}
	}
	if mixTab[0][0] != 0 || mixTab[mixBuckets-1][quantiles-1] != 256 {
		t.Errorf("the quietest class must have pure thumps and the loudest pure cracks: %d, %d", mixTab[0][0], mixTab[mixBuckets-1][quantiles-1])
	}
}

func TestPopsAreThumpsCracksAndMixesOfBothPolarities(t *testing.T) {
	p := NewPops(sr, 77, 30, 1.5, 0.8)
	p.SetBalance(PopBalanceMid) // the default is all thumps
	var thump, crack, mix, pos, neg int
	l, r := make([]int32, 1), make([]int32, 1)
	for events := uint32(0); events < 400; {
		l[0], r[0] = 0, 0
		p.Process(l, r)
		if p.Events() == events {
			continue
		}
		events = p.Events()
		switch {
		case p.live && p.crackLive:
			mix++
		case p.live:
			thump++
		case p.crackLive:
			crack++
		}
		g := p.head[0].gain
		if !p.live {
			g = p.chead[0].gain
		}
		if g > 0 {
			pos++
		} else if g < 0 {
			neg++
		}
	}
	if thump < 10 || crack < 10 || mix < 50 {
		t.Errorf("400 pops: %d thumps, %d cracks, %d mixes: want some of each", thump, crack, mix)
	}
	if pos < 100 || neg < 100 {
		t.Errorf("polarity: %d positive, %d negative", pos, neg)
	}
}

func TestBalanceMovesEventsFromThumpsToCracks(t *testing.T) {
	abs := func(v int32) int32 { return max(v, -v) }
	// count returns the events with a thump, those with a crack, and the crack's mean share of the severity (Q8 sum / events)
	count := func(bal int) (thump, crack int, share float64) {
		p := NewPops(sr, 78, 30, 1.5, 0.8)
		p.SetBalance(bal)
		l, r := make([]int32, 1), make([]int32, 1)
		var gt, gc float64
		for events := uint32(0); events < 300; {
			l[0], r[0] = 0, 0
			p.Process(l, r)
			if p.Events() == events {
				continue
			}
			events = p.Events()
			if p.live {
				thump++
				gt += float64(abs(p.head[0].gain))
			}
			if p.crackLive {
				crack++
				gc += float64(abs(p.chead[0].gain))
			}
		}
		return thump, crack, gc / (gt + gc)
	}
	if th, cr, _ := count(0); cr != 0 || th != 300 {
		t.Errorf("balance 0: %d thumps, %d cracks, want all thumps", th, cr)
	}
	if th, cr, _ := count(PopBalanceMax); th != 0 || cr != 300 {
		t.Errorf("balance 10: %d thumps, %d cracks, want all cracks", th, cr)
	}
	_, _, s3 := count(3)
	_, _, s5 := count(5)
	_, _, s8 := count(8)
	if !(s3 < s5 && s5 < s8) {
		t.Errorf("crack share at balance 3, 5, 8: %.2f, %.2f, %.2f, want rising", s3, s5, s8)
	}
}
