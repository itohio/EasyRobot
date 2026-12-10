package noise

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

func TestEveryCrackIsBrightAndDiesFast(t *testing.T) {
	for v := range crackBank {
		b := crackBank[v][:]
		// the first 3 ms hold the sound: the zero-crossing rate gives its frequency, 2 to 9 kHz (a margin each way)
		n := GenRate * 3 / 1000
		hz := float64(crossings(b, n)) / 2 / (float64(n) / GenRate)
		if hz < 1500 || hz > 10500 {
			t.Errorf("crack %d rings at about %.0f Hz, want 2 to 9 kHz", v, hz)
		}
		var peak, tail int32
		for i := range crackLen {
			a := int32(b[i])
			if a < 0 {
				a = -a
			}
			peak = max(peak, a)
			if i >= crackLen-crackLen/8 {
				tail = max(tail, a)
			}
		}
		if peak < 30000 || tail > peak/4 {
			t.Errorf("crack %d: peak %d, last eighth %d: not normalised or not dying", v, peak, tail)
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
