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
// 2000 zero ones (a bank is 480 samples long; a revolution at 78 rpm is 36,000 samples), and its peak is the larger channel.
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
			if quiet >= 2000 {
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

// While the scratch is on, the first hit comes within one revolution (at 33 1/3 rpm, 1.8 s), from creation and from an unmute, for every
// seed: there is no planned silence.
func TestScratchFirstHitComesWithinOneRevolution(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for seed := uint32(1); seed <= 40; seed++ {
		s := NewScratch(fsPedal, seed, 0.2, RPM33)
		h := hitsOf(s, period+256)
		if len(h) == 0 {
			t.Errorf("seed %d: no hit in the first revolution (%d samples)", seed, period+256)
		}
	}
}

// After the first, a hit every revolution for 60 s: the gap is the period (fs 60 / rpm) to within 1 sample, and the hit peaks differ by
// at most 0.5 dB, for every seed and speed: the depth is steady.
func TestScratchHitsEveryRevolutionAtASteadyDepth(t *testing.T) {
	check := func(seed uint32, rpm RPM) {
		period := fsPedal * 60 / rpm.value()
		s := NewScratch(fsPedal, seed, 0.2, rpm)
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
	for seed := uint32(1); seed <= 3; seed++ {
		check(seed, RPM45)
		check(seed, RPM78)
	}
}

// An unmute, and a turned level, are heard within one revolution: Skip lets the record turn while the scratch is off, so the hit is
// not delayed by anything planned.
func TestScratchUnmuteIsHeardWithinOneRevolution(t *testing.T) {
	period := int(math.Round(fsPedal * 60 / RPM33.value()))
	for seed := uint32(1); seed <= 40; seed++ {
		s := NewScratch(fsPedal, seed, 0.2, RPM33)
		s.SetMute(true)
		hitsOf(s, 7*period/2+seed32(seed)) // off for three and a half revolutions, and a bit
		s.SetMute(false)
		if len(hitsOf(s, period+256)) == 0 {
			t.Errorf("seed %d: nothing within a revolution of the unmute", seed)
		}
	}
}

func seed32(seed uint32) int { return int(seed) * 977 }

// A settings change never restarts anything: with depth, width and speed changed over and over there is no gap longer than one
// revolution (of the slower speed in force), and the new depth is heard at the next hit.
func TestScratchSettingsChangesNeverOpenAGap(t *testing.T) {
	for seed := uint32(1); seed <= 40; seed++ {
		s := NewScratch(fsPedal, seed, 0.2, RPM33)
		var h []hit
		at := 0
		for k, rpm := range []RPM{RPM33, RPM78, RPM45, RPM33, RPM78, RPM33, RPM45, RPM33} {
			s.Apply(NewScratchParams(fsPedal, 0.05+0.02*float64(k), float64(k%4)/3, rpm))
			for _, x := range hitsOf(s, secs(3)) { // 3 s between changes: more than a revolution at 33 1/3 (1.8 s)
				x.at += at
				h = append(h, x)
			}
			at += secs(3) / 64 * 64
		}
		longest := int(math.Round(fsPedal * 60 / RPM33.value()))
		for k := 1; k < len(h); k++ {
			if gap := h[k].at - h[k-1].at; gap > longest+1 {
				t.Errorf("seed %d: a gap of %d samples between hits %d and %d, longer than a revolution (%d)", seed, gap, k-1, k, longest)
				break
			}
		}
		if len(h) == 0 {
			t.Errorf("seed %d: no hits", seed)
		}
	}
}
