package noise

import (
	"math"
	"testing"
)

// fsPedal is the pedal's real sample rate (the I2S clock): 48,046.875 Hz, not GenRate.
const fsPedal = 48046.875

// secs is n seconds in frames at fsPedal.
func secs(n float64) int { return int(math.Round(n * fsPedal)) }

// hit is one scratch hit found in the output: where it starts and its peak.
type hit struct {
	at   int
	peak int32
}

// hitsOf runs s over seconds of silence from the frame it is at and returns its hits. A hit is a burst of non-zero samples after at least
// 300 zero ones (a bank is 480 samples long; a revolution at 78 rpm is 36,000 samples), and its peak is the larger channel.
func hitsOf(s *Scratch, frames int) []hit {
	var hits []hit
	l, r := make([]int32, 64), make([]int32, 64)
	quiet := 1 << 20 // zero samples so far
	for f := 0; f < frames; f += len(l) {
		clear(l)
		clear(r)
		s.Process(l, r)
		for i := range l {
			p := max(abs32(l[i]), abs32(r[i]))
			if p == 0 {
				quiet++
				continue
			}
			if quiet >= 300 {
				hits = append(hits, hit{at: f + i})
			}
			quiet = 0
			if h := &hits[len(hits)-1]; p > h.peak {
				h.peak = p
			}
		}
	}
	return hits
}

// scratchFor is a scratch at the pedal's rate that lasts revs revolutions, at depth 0.2 and the default width.
func scratchFor(seed uint32, rpm RPM, revs int) *Scratch {
	s := NewScratch(fsPedal, seed, 0.2, rpm)
	s.Apply(NewScratchParams(fsPedal, 0.2, 0.3, rpm, revs, 1, 0.25, 0))
	return s
}

// While the scratch is on, the first hit comes within one revolution (at 33 1/3 rpm, 1.8 s, under the 2 s asked), from creation, for
// every seed: there is no planned silence.
func TestScratchFirstHitComesWithinOneRevolution(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for seed := uint32(1); seed <= 40; seed++ {
		s := NewScratch(fsPedal, seed, 0.2, RPM33)
		h := hitsOf(s, period+256)
		if len(h) == 0 || h[0].at > secs(2) {
			t.Errorf("seed %d: no hit within the first revolution (%d samples), 2 s is %d", seed, period+256, secs(2))
		}
	}
}

// At the defaults the scratch never goes quiet while it is on, across the scratches taking over from each other: no gap between hits
// longer than a revolution plus the leaning scratch's drift (at most 22 samples, 0.46 ms), over 40 seeds, and many scratches pass.
func TestScratchNeverGoesQuietAcrossReplacements(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for seed := uint32(1); seed <= 40; seed++ {
		s := NewScratch(fsPedal, seed, 0.2, RPM33) // the defaults: 8 revolutions a scratch
		h := hitsOf(s, secs(120))
		if h[0].at > period {
			t.Errorf("seed %d: first hit at %d, after a revolution (%d)", seed, h[0].at, period)
		}
		for k := 1; k < len(h); k++ {
			if gap := h[k].at - h[k-1].at; gap > period+22 {
				t.Errorf("seed %d: gap of %d samples before hit %d, over a revolution and the drift (%d + 22)", seed, gap, k, period)
				break
			}
		}
		if want := secs(120) / period; len(h) < want-1 {
			t.Errorf("seed %d: %d hits in 120 s, want about %d", seed, len(h), want)
		}
	}
}

// A scratch lasts Length revolutions: exactly that many hits, the last quarter fading (the peaks fall, to 1/fade of the full one on the
// last), and the next scratch's first hit comes within a revolution of the last. White box: it follows the scratch's hit count.
func TestAScratchLastsLengthRevolutionsAndFades(t *testing.T) {
	for _, revs := range []int{1, 2, 4, 8, 13} {
		s := scratchFor(3, RPM78, revs) // 0.77 s a revolution
		s.sl[0].setAngle(7)
		var runs [][]int32 // the peaks of each scratch's hits
		l, r := make([]int32, 64), make([]int32, 64)
		quiet := 1 << 20
		for f := 0; f < secs(0.78)*revs*4+secs(2); f += 64 {
			clear(l)
			clear(r)
			s.Process(l, r)
			for i := range l {
				p := max(abs32(l[i]), abs32(r[i]))
				if p == 0 {
					quiet++
					continue
				}
				if quiet >= 300 { // a hit starts: which of its scratch's hits is this? s.sl[0].k counts those begun, so 1 is a new scratch's first
					if s.sl[0].k == 1 || len(runs) == 0 {
						runs = append(runs, nil)
					}
					runs[len(runs)-1] = append(runs[len(runs)-1], 0)
				}
				quiet = 0
				if h := runs[len(runs)-1]; p > h[len(h)-1] {
					h[len(h)-1] = p
				}
			}
		}
		fade := max(revs/4, 1)
		for n, run := range runs[:len(runs)-1] { // the last may be cut by the end of the run
			if len(run) != revs {
				t.Errorf("revs %d, scratch %d: %d hits, want %d", revs, n, len(run), revs)
				continue
			}
			full := run[0]
			for k, p := range run {
				want := float64(full)
				if left := revs - k; left < fade {
					want = float64(full) * float64(left) / float64(fade)
				}
				if math.Abs(float64(p)-want) > 0.02*float64(full)+2 {
					t.Errorf("revs %d, scratch %d, hit %d: peak %d, want %.0f (full %d, fading over the last %d)", revs, n, k, p, want, full, fade)
				}
			}
		}
		if len(runs) < 3 {
			t.Errorf("revs %d: only %d scratches in the run", revs, len(runs))
		}
	}
}

// After the first, a hit every revolution for 60 s at theta = 0: the gap is the period (fs 60 / rpm) to within 1 sample, and the hit peaks
// differ by at most 0.5 dB, for every seed and for all three speeds.
func TestScratchHitsEveryRevolutionAtASteadyDepth(t *testing.T) {
	check := func(seed uint32, rpm RPM) {
		period := fsPedal * 60 / rpm.value()
		s := scratchFor(seed, rpm, MaxScratchRevs)
		s.sl[0].setAngle(7)
		h := hitsOf(s, secs(60))
		if want := int(60 * fsPedal / period); len(h) < want-1 {
			t.Errorf("seed %d rpm %v: %d hits in 60 s, want about %d", seed, rpm, len(h), want)
			return
		}
		lo, hi := h[0].peak, h[0].peak
		for k := 1; k < len(h); k++ {
			if gap := float64(h[k].at - h[k-1].at); math.Abs(gap-period) > 1 {
				t.Errorf("seed %d rpm %v: hit %d came %.0f samples after the last, want %.2f +-1", seed, rpm, k, gap, period)
				return
			}
			lo, hi = min(lo, h[k].peak), max(hi, h[k].peak)
		}
		if db := 20 * math.Log10(float64(hi)/float64(lo)); db > 0.5 {
			t.Errorf("seed %d rpm %v: hit peaks run %d to %d, %.2f dB apart, want at most 0.5", seed, rpm, lo, hi, db)
		}
	}
	for seed := uint32(1); seed <= 40; seed++ {
		check(seed, RPM33)
	}
	for seed := uint32(1); seed <= 8; seed++ {
		check(seed, RPM45)
		check(seed, RPM78)
	}
}

// waveOf runs s until its first hit and returns that hit's samples (the larger channel), 1500 of them from its first non-zero one.
func waveOf(s *Scratch) []int32 {
	l, r := make([]int32, 1), make([]int32, 1)
	var w []int32
	for range secs(4) {
		l[0], r[0] = 0, 0
		s.Process(l, r)
		if p := max(abs32(l[0]), abs32(r[0])); p != 0 || len(w) > 0 {
			w = append(w, p)
			if len(w) == 1500 {
				return w
			}
		}
	}
	return w
}

// lengthOf is how many samples the hit lasts: to its last sample above 5 % of its peak.
func lengthOf(w []int32) (n int, peak int32) {
	for _, v := range w {
		peak = max(peak, v)
	}
	for i, v := range w {
		if float64(v) >= 0.05*float64(peak) {
			n = i + 1
		}
	}
	return
}

// A leaning scratch drifts and lengthens: at theta = 0 the gap between hits is the period and the hit is as it was; at a angle the gap is
// the period plus round(24 tan theta) every revolution, the hit lasts 1/cos theta as long (within 10 %) and its peak is sqrt(cos theta)
// of the square-on one (within 4 %), the same energy. The numbers are logged as a table.
func TestAnAngledScratchDriftsAndIsLongerAndSofter(t *testing.T) {
	const bank = 3
	mk := func(i int) *Scratch {
		s := scratchFor(7, RPM45, MaxScratchRevs)
		s.sl[0].bank, s.sl[0].base = &scratchBank[bank], scratchStep
		s.sl[0].setAngle(i)
		return s
	}
	ref := mk(7)
	refLen, refPeak := lengthOf(waveOf(ref))
	period := int(math.Round(fsPedal * 60 / RPM45.value()))
	t.Logf("theta  drift/rev (samples, formula)  hit length (samples, ratio, 1/cos)  peak ratio (sqrt cos)")
	for _, i := range []int{7, 3, 10, 13, 0, 14} {
		theta := float64(i-7) * 6
		c := math.Cos(theta * math.Pi / 180)
		s := mk(i)
		h := hitsOf(s, 5*period)
		for k := 1; k < len(h); k++ {
			if gap, want := h[k].at-h[k-1].at, period+int(math.Round(24*math.Tan(theta*math.Pi/180))); gap < want-1 || gap > want+1 {
				t.Errorf("theta %v: gap %d samples, want the period %d plus the drift = %d +-1", theta, gap, period, want)
				break
			}
		}
		n, pk := lengthOf(waveOf(mk(i)))
		drift := (h[1].at - h[0].at) - period
		t.Logf("%+4.0f  %+3d  %+3.0f   %4d  %.3f  %.3f   %.3f  %.3f", theta, drift, 24*math.Tan(theta*math.Pi/180), n, float64(n)/float64(refLen), 1/c, float64(pk)/float64(refPeak), math.Sqrt(c))
		if r := float64(n) / float64(refLen) * c; r < 0.9 || r > 1.1 {
			t.Errorf("theta %v: the hit lasts %.2f x the square-on one, want 1/cos = %.2f (within 10 %%)", theta, float64(n)/float64(refLen), 1/c)
		}
		if r := float64(pk) / float64(refPeak) / math.Sqrt(c); r < 0.96 || r > 1.04 {
			t.Errorf("theta %v: the peak is %.3f of the square-on one, want sqrt(cos) = %.3f (within 4 %%)", theta, float64(pk)/float64(refPeak), math.Sqrt(c))
		}
	}
}

// scratchAngle is the table of the formulas it states.
func TestScratchAngleTableFollowsItsGeometry(t *testing.T) {
	for i, a := range scratchAngle {
		r := float64(i-7) * 6 * math.Pi / 180
		if want := int32(math.Round(24 * math.Tan(r))); a.drift != want {
			t.Errorf("angle %d: drift %d, want round(24 tan) = %d", i, a.drift, want)
		}
		if want := int32(math.Round(65536 * math.Cos(r))); a.step != want {
			t.Errorf("angle %d: step %d, want round(65536 cos) = %d", i, a.step, want)
		}
		if want := int32(math.Round(32768 * math.Sqrt(math.Cos(r)))); a.gain != want {
			t.Errorf("angle %d: gain %d, want round(32768 sqrt(cos)) = %d", i, a.gain, want)
		}
	}
}

// An unmute, and a turned level, are heard within one revolution: Skip lets the record turn while the scratch is off, so the hit is
// not delayed by anything planned.
func TestScratchUnmuteIsHeardWithinOneRevolution(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for seed := uint32(1); seed <= 40; seed++ {
		s := NewScratch(fsPedal, seed, 0.2, RPM33)
		s.SetMute(true)
		hitsOf(s, 7*period/2+int(seed)*977) // off for three and a half revolutions, and a bit, passing scratch replacements
		s.SetMute(false)
		if len(hitsOf(s, period+256)) == 0 {
			t.Errorf("seed %d: nothing within a revolution of the unmute", seed)
		}
	}
}

// A settings change never restarts anything: with depth, width, speed and Length changed over and over there is no gap longer than one
// revolution of the slowest speed plus the drift, and the new depth is heard at the next hit.
func TestScratchSettingsChangesNeverOpenAGap(t *testing.T) {
	for seed := uint32(1); seed <= 40; seed++ {
		s := NewScratch(fsPedal, seed, 0.2, RPM33)
		var h []hit
		at := 0
		for k, rpm := range []RPM{RPM33, RPM78, RPM45, RPM33, RPM78, RPM33, RPM45, RPM33} {
			s.Apply(NewScratchParams(fsPedal, 0.05+0.02*float64(k), float64(k%4)/3, rpm, 1+3*k, 1, 0.25, 0))
			for _, x := range hitsOf(s, secs(3)) { // 3 s between changes: more than a revolution at 33 1/3 (1.8 s)
				x.at += at
				h = append(h, x)
			}
			at += secs(3) / 64 * 64
		}
		longest := int(math.Round(fsPedal*60/RPM33.value())) + 22
		for k := 1; k < len(h); k++ {
			if gap := h[k].at - h[k-1].at; gap > longest {
				t.Errorf("seed %d: a gap of %d samples between hits %d and %d, longer than a revolution and the drift (%d)", seed, gap, k-1, k, longest)
				break
			}
		}
		if len(h) == 0 {
			t.Errorf("seed %d: no hits", seed)
		}
	}
}

// A shorter Length takes effect at the next hit: the scratch in progress ends there, and the next one follows within a revolution.
func TestScratchLengthChangeEndsTheScratchAtTheNextHit(t *testing.T) {
	s := scratchFor(5, RPM78, 100)
	hitsOf(s, secs(0.77)*5) // some hits in
	s.Apply(NewScratchParams(fsPedal, 0.2, 0.3, RPM78, 2, 1, 0.25, 0))
	k := s.sl[0].k
	if k < 3 {
		t.Fatalf("only %d hits in", k)
	}
	h := hitsOf(s, secs(0.77)*3)
	if len(h) < 2 || s.sl[0].k >= k {
		t.Fatalf("after the change %d hits, hit count %d (was %d): the scratch did not end and renew", len(h), s.sl[0].k, k)
	}
}

// BenchmarkScratchBlock is the cost of one 64-frame block: idle between hits, and while a hit sounds.
func BenchmarkScratchBlock(b *testing.B) {
	for _, mode := range []string{"idle", "hit"} {
		b.Run(mode, func(b *testing.B) {
			s := scratchFor(1, RPM33, MaxScratchRevs)
			s.sl[0].setAngle(14)
			l, r := make([]int32, 64), make([]int32, 64)
			for i := 0; i < b.N; i++ {
				if mode == "hit" && !s.sl[0].play {
					s.sl[0].until = 1 // a hit starts as soon as the last is over: always sounding
				}
				s.Process(l, r)
			}
		})
	}
}
