package noise

import (
	"math"
	"testing"
)

// manyFor is a scratch with count scratches, a Length of revs revolutions, the decay and the depth variation, at depth 0.2.
func manyFor(seed uint32, rpm RPM, revs, count int, decay, vary float64) *Scratch {
	s := NewScratch(fsPedal, seed, 0.2, rpm)
	s.Apply(NewScratchParams(fsPedal, 0.2, 0.3, rpm, revs, count, decay, vary))
	return s
}

// circ is the distance of a and b around a circle of length p.
func circ(a, b, p int) int {
	d := ((a-b)%p + p) % p
	return min(d, p-d)
}

// Count = 3: three scratches, each at its own angle: three hits in the first revolution at least a sixteenth of a revolution apart, and
// each comes back a revolution later (within the drift), for every seed.
func TestCountScratchesHaveTheirOwnPhasesInTheRevolution(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for seed := uint32(1); seed <= 40; seed++ {
		h := hitsOf(manyFor(seed, RPM33, 8, 3, 0.25, 0), 2*period)
		var first []hit
		for _, x := range h {
			if x.at <= period {
				first = append(first, x)
			}
		}
		if len(first) != 3 {
			t.Errorf("seed %d: %d hits in the first revolution, want 3 (one a scratch)", seed, len(first))
			continue
		}
		for a := range first {
			for b := a + 1; b < len(first); b++ {
				if d := circ(first[a].at, first[b].at, period); d < period/16-1 {
					t.Errorf("seed %d: scratches %d and %d are %d samples apart round the record, want at least %d", seed, a, b, d, period/16)
				}
			}
			again := false
			for _, x := range h {
				if d := x.at - first[a].at - period; d >= -22 && d <= 22 {
					again = true
				}
			}
			if !again {
				t.Errorf("seed %d: scratch %d did not come round again a revolution later", seed, a)
			}
		}
	}
}

// Count is capped, 0 is silent, and the number of hits a revolution follows it.
func TestCountIsCappedAndZeroIsSilent(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for _, c := range []struct{ set, want int }{{0, 0}, {1, 1}, {2, 2}, {4, 4}, {100, MaxScratches}} {
		perRev := 0
		h := hitsOf(manyFor(9, RPM33, 1000, c.set, 0.25, 0), 3*period)
		for _, x := range h {
			if x.at > period && x.at <= 2*period {
				perRev++
			}
		}
		if perRev != c.want {
			t.Errorf("count %d: %d hits in the second revolution, want %d", c.set, perRev, c.want)
		}
	}
}

// A changed Count is heard without a restart: raised, the new scratches sound within a revolution; lowered, the extra scratches end at
// their next hit; and the record is never quiet for a revolution while one is on.
func TestCountChangesRestartNothing(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for seed := uint32(1); seed <= 40; seed++ {
		s := manyFor(seed, RPM33, 1000, 1, 0.25, 0)
		hitsOf(s, 2*period)
		for s.sl[0].play { // let a hit in progress end, so the next window starts in silence
			hitsOf(s, 64)
		}
		s.Apply(NewScratchParams(fsPedal, 0.2, 0.3, RPM33, 1000, 3, 0.25, 0))
		up := hitsOf(s, period)
		if len(up) != 3 {
			t.Errorf("seed %d: %d hits in the revolution after Count 1 -> 3, want 3", seed, len(up))
		}
		s.Apply(NewScratchParams(fsPedal, 0.2, 0.3, RPM33, 1000, 1, 0.25, 0))
		hitsOf(s, period+256) // the two extra scratches' next hits are due within this revolution: they end there
		down := hitsOf(s, 2*period)
		if len(down) < 1 || len(down) > 3 {
			t.Errorf("seed %d: %d hits in two revolutions after Count 3 -> 1, want 1 or 2 (the one scratch)", seed, len(down))
		}
	}
}

// Decay 0 cuts a scratch off: all its hits are as loud as the first; the default (a quarter) fades the last ones; Decay 1 fades from the
// second hit on, so each is quieter than the one before.
func TestDecayIsTheFadingShareOfAScratchsLife(t *testing.T) {
	peaks := func(decay float64) []int32 {
		s := manyFor(3, RPM78, 8, 1, decay, 0)
		s.sl[0].setAngle(7)
		var p []int32
		for _, h := range hitsOf(s, 8*secs(0.78)-secs(0.4)) { // the scratch's eight hits and no more
			p = append(p, h.peak)
		}
		return p
	}
	cut, def, full := peaks(0), peaks(0.25), peaks(1)
	if len(cut) != 8 || len(def) != 8 || len(full) != 8 {
		t.Fatalf("hits of a scratch: %d, %d, %d, want 8", len(cut), len(def), len(full))
	}
	for k := range cut {
		if cut[k] != cut[0] {
			t.Errorf("decay 0: hit %d peaks at %d, the first at %d: it should cut off, not fade", k, cut[k], cut[0])
		}
	}
	if def[0] != cut[0] || def[6] != cut[0] || def[7] >= cut[0]*3/4 || def[7] < cut[0]/3 {
		t.Errorf("decay 0.25: peaks %v, want the first six at %d and the last at about half", def, cut[0])
	}
	for k := 1; k < 8; k++ {
		if full[k] >= full[k-1] {
			t.Errorf("decay 1: hit %d (%d) is not quieter than hit %d (%d)", k, full[k], k-1, full[k-1])
		}
	}
}

// Depth variation 0 gives equal hits; with it, the hits differ from each other and stay within +-50 % of the depth (-6 to +3.5 dB), more
// at 1 than at 0.4.
func TestDepthVariationSpreadsTheHitsAroundTheDepth(t *testing.T) {
	spread := func(vary float64) (lo, hi int32) {
		s := manyFor(4, RPM78, MaxScratchRevs, 1, 0.25, vary)
		s.sl[0].setAngle(7)
		h := hitsOf(s, secs(0.77)*200)
		lo, hi = h[0].peak, h[0].peak
		for _, x := range h {
			lo, hi = min(lo, x.peak), max(hi, x.peak)
		}
		return
	}
	lo0, hi0 := spread(0)
	if lo0 != hi0 {
		t.Errorf("variation 0: peaks %d to %d, want equal hits", lo0, hi0)
	}
	lo1, hi1 := spread(1)
	loh, hih := spread(0.4)
	db := func(a, b int32) float64 { return 20 * math.Log10(float64(a)/float64(b)) }
	if d1, dh := db(hi1, lo1), db(hih, loh); d1 < 3 || dh < 1 || d1 <= dh {
		t.Errorf("variation 1 spreads the peaks %.1f dB, variation 0.4 %.1f dB: want 1 wider, both audible", d1, dh)
	}
	if up, down := db(hi1, lo0), db(lo1, lo0); up > 3.7 || down < -6.1 {
		t.Errorf("variation 1: peaks from %+.1f to %+.1f dB of the depth, want within -6 to +3.5", down, up)
	}
}

// BenchmarkScratchBlockCount is the cost of one 64-frame block with Count scratches all sounding a hit: the worst case.
func BenchmarkScratchBlockCount(b *testing.B) {
	s := manyFor(1, RPM33, MaxScratchRevs, MaxScratches, 0.25, 0.5)
	l, r := make([]int32, 64), make([]int32, 64)
	for i := 0; i < b.N; i++ {
		for j := range s.sl {
			if !s.sl[j].play {
				s.sl[j].until = 1
			}
		}
		s.Process(l, r)
	}
}
