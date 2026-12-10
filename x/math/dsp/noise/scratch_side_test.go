package noise

import (
	"math"
	"sort"
	"testing"
)

// sideScratch returns a Scratch with max scratches a side, lengthMin median minutes, sideMin minutes a side and decayDB per later one.
func sideScratch(seed uint32, maxCount int, lengthMin, sideMin, decayDB float64) *Scratch {
	s := NewScratch(sr, seed, 0.5, RPM33)
	s.Apply(NewScratchParams(sr, maxCount, lengthMin, sideMin, decayDB, 0.5, 0.3, RPM33, 0, 0))
	return s
}

// The count of a side is random up to the Scratches maximum, mostly one: the owner's "usually there is 1 or two scratches. usually one".
func TestASidesScratchCountIsRandomUpToTheMaximumAndMostlyOne(t *testing.T) {
	const sides = 20000
	for _, c := range []struct {
		max            int
		one, two, more float64 // the expected shares
	}{
		{1, 1, 0, 0},
		{2, 800.0 / 970, 170.0 / 970, 0},
		{5, 0.80, 0.17, 0.03},
	} {
		s := sideScratch(7, c.max, 3, 22, 6)
		var count [MaxScratches + 1]int
		for range sides {
			s.startSide()
			_, n := s.Plan()
			if n < 1 || n > c.max {
				t.Fatalf("maximum %d: a side with %d scratches", c.max, n)
			}
			count[n]++
		}
		one, two := float64(count[1])/sides, float64(count[2])/sides
		more := 1 - one - two
		t.Logf("maximum %d: one %.3f, two %.3f, more %.3f (want %.3f, %.3f, %.3f)", c.max, one, two, more, c.one, c.two, c.more)
		if math.Abs(one-c.one) > 0.02 || math.Abs(two-c.two) > 0.02 || math.Abs(more-c.more) > 0.01 {
			t.Errorf("maximum %d: shares %.3f %.3f %.3f, want %.3f %.3f %.3f (+-2 %%)", c.max, one, two, more, c.one, c.two, c.more)
		}
	}
	s := sideScratch(7, 0, 3, 22, 6)
	s.startSide()
	if _, n := s.Plan(); n != 0 {
		t.Errorf("maximum 0 planned %d scratches", n)
	}
}

// Each scratch lasts at least a minute, its length is random around the Length control (the median of the ones the side does not cut
// short; at Length 10 in a 22-minute side about half are cut short, which the spec says), and it starts at a random moment of the side.
func TestScratchesLastAtLeastAMinuteAroundTheLengthAndStartAnywhere(t *testing.T) {
	const sides = 20000
	for _, lengthMin := range []float64{1, 3, 10} {
		s := sideScratch(8, 2, lengthMin, 90, 6) // a long side, so that few scratches are cut short and the median reads the Length
		minDur := int32(60 * sr)
		var durs, starts []float64
		for range sides {
			s.startSide()
			plan, n := s.Plan()
			for _, p := range plan[:n] {
				if p.Dur < minDur {
					t.Fatalf("Length %.0f: a scratch of %d samples, under a minute", lengthMin, p.Dur)
				}
				if p.Start < 0 || p.Start > s.side-minDur || p.Start+p.Dur > s.side {
					t.Fatalf("Length %.0f: a scratch from %d for %d in a side of %d", lengthMin, p.Start, p.Dur, s.side)
				}
				starts = append(starts, float64(p.Start)/float64(s.side-minDur))
				if p.Start+p.Dur < s.side { // not cut short by the side's end
					durs = append(durs, float64(p.Dur)/sr/60)
				}
			}
		}
		sort.Float64s(durs)
		med := durs[len(durs)/2]
		var mean float64
		for _, v := range starts {
			mean += v / float64(len(starts))
		}
		t.Logf("Length %.0f min: median duration %.2f min over %d scratches (%.0f %% cut short by the side), start at %.3f of the room on average", lengthMin, med, len(durs), 100*(1-float64(len(durs))/float64(len(starts))), mean)
		if lengthMin >= 3 && math.Abs(med/lengthMin-1) > 0.10 { // at Length 1 the one-minute floor lifts the median
			t.Errorf("Length %.0f: median duration %.2f min", lengthMin, med)
		}
		if lengthMin == 1 && (med < 1 || med > 1.4) {
			t.Errorf("Length 1: median duration %.2f min, want 1 to 1.4 (the floor lifts it)", med)
		}
		if mean < 0.47 || mean > 0.53 {
			t.Errorf("Length %.0f: starts average %.3f of the room, want 0.5 (uniform)", lengthMin, mean)
		}
	}
}

// The first scratch in time is the definitive one; each later one is smaller by the Decay.
func TestEachLaterScratchIsSmallerByTheDecay(t *testing.T) {
	for _, db := range []float64{0, 3, 6, 12} {
		s := sideScratch(9, 5, 3, 60, db)
		want := math.Pow(10, -db/20)
		checked := 0
		for range 2000 {
			s.startSide()
			plan, n := s.Plan()
			if plan[0].Gain != Q15One {
				t.Fatalf("decay %.0f dB: the first scratch has gain %d, want full scale %d", db, plan[0].Gain, Q15One)
			}
			for i := 1; i < n; i++ {
				if plan[i].Start < plan[i-1].Start {
					t.Fatal("the plan is not sorted by start")
				}
				got := float64(plan[i].Gain) / float64(plan[i-1].Gain)
				if math.Abs(got/want-1) > 0.01 && plan[i].Gain > 200 {
					t.Fatalf("decay %.0f dB: scratch %d is %.3f of the one before, want %.3f", db, i, got, want)
				}
				checked++
			}
		}
		if checked == 0 {
			t.Fatal("no side had a second scratch")
		}
	}
}

// Overlaps are rare: a scratch that would start inside an earlier one is drawn again (three times). With the defaults (2 a side, 3 min, 22
// min sides) and with the most the control allows.
func TestScratchesRarelyOverlap(t *testing.T) {
	for _, c := range []struct {
		max   int
		limit float64 // the share of two-scratch-or-more sides with an overlap
	}{{2, 0.02}, {5, 0.04}} {
		s := sideScratch(10, c.max, 3, 22, 6)
		var multi, overlapped int
		for range 50000 {
			s.startSide()
			plan, n := s.Plan()
			if n < 2 {
				continue
			}
			multi++
			for i := 1; i < n; i++ {
				if plan[i].Start < plan[i-1].Start+plan[i-1].Dur {
					overlapped++
					break
				}
			}
		}
		share := float64(overlapped) / float64(multi)
		t.Logf("maximum %d: %.2f %% of the %d sides with 2 or more scratches have an overlap", c.max, 100*share, multi)
		if share > c.limit {
			t.Errorf("maximum %d: %.2f %% of the multi-scratch sides overlap, want under %.0f %%", c.max, 100*share, 100*c.limit)
		}
	}
}

// A scratch is hit once per revolution for as many revolutions as it lasts: hundreds, minutes at 33 1/3 rpm.
func TestAThreeMinuteScratchHasAHundredRevolutions(t *testing.T) {
	for _, c := range []struct {
		rpm  RPM
		revs int32
	}{{RPM33, 100}, {RPM45, 135}, {RPM78, 234}} {
		s := NewScratch(sr, 11, 0.5, c.rpm)
		s.sides, s.replan, s.until = 1, false, 1<<30
		s.born(PlannedScratch{Dur: 180 * sr, Gain: Q15One})
		if got := s.slots[0].left; got < c.revs-1 || got > c.revs+1 {
			t.Errorf("rpm %d: %d revolutions in 3 minutes, want %d", c.rpm, got, c.revs)
		}
	}
}

// A new random side begins at power-up and after Side minutes, and a changed control starts a new one at once.
func TestANewSideBeginsAtPowerUpAndAfterTheSideMinutes(t *testing.T) {
	const sideMin = 5
	s := sideScratch(12, 2, 1, sideMin, 6)
	l, r := make([]int32, 64), make([]int32, 64)
	if s.Sides() != 0 {
		t.Fatal("a side began before the first sample")
	}
	s.Process(l, r)
	if s.Sides() != 1 {
		t.Fatalf("%d sides after the first block, want 1 (power-up)", s.Sides())
	}
	var begins []int
	last := s.Sides()
	for i := 64; i < 17*60*sr; i += 64 {
		s.Process(l, r)
		if s.Sides() != last {
			last = s.Sides()
			begins = append(begins, i)
		}
	}
	want := []int{sideMin * 60 * sr, 2 * sideMin * 60 * sr, 3 * sideMin * 60 * sr}
	if len(begins) != len(want) {
		t.Fatalf("sides began at %v samples, want 3 more at %v", begins, want)
	}
	for k := range want {
		if d := begins[k] - want[k]; d < -128 || d > 128 {
			t.Errorf("side %d began at %d, want %d +-128", k+2, begins[k], want[k])
		}
	}
	s.Apply(NewScratchParams(sr, 4, 1, sideMin, 6, 0.5, 0.3, RPM33, 0, 0)) // the count changes: a new side at once
	before := s.Sides()
	s.Process(l, r)
	s.Process(l, r)
	if s.Sides() != before+1 {
		t.Errorf("changing the maximum began %d sides, want 1", s.Sides()-before)
	}
	if _, n := s.Plan(); n < 1 || n > 4 {
		t.Errorf("the new side plans %d scratches for a maximum of 4", n)
	}
}

// Whatever the settings, the pool of slots never runs over, scratches end with their side, and nothing is heard from Scratches 0.
func TestASideNeverOverfillsThePoolAndZeroScratchesIsSilent(t *testing.T) {
	s := sideScratch(13, 5, 10, 12, 0)
	var five []PlannedScratch // five scratches of 6 minutes starting 10 s apart: all overlap
	for k := range 5 {
		five = append(five, PlannedScratch{Start: int32(k * 10 * sr), Dur: 6 * 60 * sr, Gain: Q15One})
	}
	s.BeginSide(five)
	l, r := make([]int32, 64), make([]int32, 64)
	most := 0
	for i := 0; i < 40*60*sr; i += 64 {
		clear(l)
		clear(r)
		s.Process(l, r)
		most = max(most, s.Active())
		if s.Active() > scratchSlots {
			t.Fatalf("%d slots in use of %d", s.Active(), scratchSlots)
		}
	}
	if most < 5 {
		t.Errorf("five overlapping 6-minute scratches never sounded together (most %d)", most)
	}
	z := sideScratch(14, 0, 3, 22, 6)
	for i := 0; i < 30*60*sr; i += 64 {
		clear(l)
		clear(r)
		z.Process(l, r)
		if z.Active() != 0 || peak(l) != 0 {
			t.Fatal("Scratches 0 made a sound")
		}
	}
	if z.Births() != 0 {
		t.Errorf("Scratches 0 started %d scratches", z.Births())
	}
}

// Each scratch has a small amplitude of its own, +-20 % at the pedal's setting, on top of the decay order ("they vary in amplitude").
func TestEachScratchHasItsOwnAmplitudeWithinTheJitter(t *testing.T) {
	for _, j := range []float64{0, 0.2} {
		s := handScratch(31, 0.5, RPM33, 0)
		s.Apply(NewScratchParams(sr, 2, 3, 22, 6, 0.5, 0.3, RPM33, 0, 0).WithJitter(j))
		_, depth, _ := births(s, 5000)
		base := 0.5 * Q15One
		lo, hi := math.Inf(1), math.Inf(-1)
		for _, d := range depth {
			lo, hi = math.Min(lo, d/base), math.Max(hi, d/base)
		}
		_, sd := stats(depth)
		t.Logf("jitter %.1f: depth %.3f to %.3f of the definitive, sd %.3f", j, lo, hi, sd/base)
		if j == 0 && (lo != 1 || hi != 1) {
			t.Errorf("no jitter: depths %.3f to %.3f, want exactly 1", lo, hi)
		}
		if j > 0 && (lo < 1-j-0.01 || hi > 1+j+0.01 || sd/base < 0.5*j/math.Sqrt(3) || hi-lo < 0.8*2*j) {
			t.Errorf("jitter %.1f: depths %.3f to %.3f, sd %.3f: want within +-%.0f %% and spread over it", j, lo, hi, sd/base, 100*j)
		}
	}
}

// The record keeps turning while the scratch is muted: the side clock advances by the muted samples, nothing is heard, and unmuting
// lands in the middle of the side, in the middle of a scratch that is still running.
func TestTheRecordKeepsTurningWhileMuted(t *testing.T) {
	s := sideScratch(21, 2, 3, 22, 6)
	s.BeginSide([]PlannedScratch{{Start: 10 * sr, Dur: 120 * sr, Gain: Q15One}})
	l, r := make([]int32, 64), make([]int32, 64)
	for i := 0; i < 5*sr; i += 64 { // 5 s in: the scratch has not begun
		s.Process(l, r)
	}
	before := s.SidePos()
	s.SetMute(true)
	blocks := 40 * sr / 64 // 40 s muted: the scratch began at 10 s and is 45 s into its 120
	for range blocks {
		clear(l)
		clear(r)
		s.Process(l, r)
		if peak(l) != 0 || s.Active() != 0 {
			t.Fatal("a muted scratch made a sound or held a slot")
		}
	}
	if got, want := s.SidePos()-before, int32(blocks*64); got < want-64 || got > want+64 {
		t.Errorf("the side moved %d samples while muted for %d, want %d", got, blocks*64, want)
	}
	s.SetMute(false)
	s.Process(l, r)
	if s.Active() != 1 {
		t.Fatalf("%d scratches sounding after unmuting in the middle of one, want 1", s.Active())
	}
	if rest, want := s.slots[0].left, (120*sr-(s.SidePos()-10*sr))/s.period; rest < want-1 || rest > want+1 {
		t.Errorf("the scratch resumed with %d revolutions left, want about %d (what is left of its 120 s)", rest, want)
	}
}

// A side that ends while muted begins a new random plan, and the clock is where the record would be.
func TestASideEndingWhileMutedBeginsANewPlan(t *testing.T) {
	const sideMin = 5
	s := sideScratch(22, 2, 1, sideMin, 6)
	l, r := make([]int32, 64), make([]int32, 64)
	s.Process(l, r) // the first side begins
	s.SetMute(true)
	blocks := 7 * 60 * sr / 64 // 7 minutes: 2 minutes into the second side
	for range blocks {
		s.Process(l, r)
	}
	if s.Sides() != 2 {
		t.Fatalf("%d sides began, want 2 (one at the start, one while muted)", s.Sides())
	}
	if got, want := s.SidePos(), int32((64+blocks*64)-sideMin*60*sr); got < want-64 || got > want+64 {
		t.Errorf("the side position is %d, want %d (2 minutes into the new side)", got, want)
	}
	if _, n := s.Plan(); n < 1 {
		t.Errorf("the new side has %d scratches", n)
	}
}
