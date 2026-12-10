package noise

import "testing"

// runScratch processes seconds of silence and returns the largest |sample| and the most slots that were sounding at once.
func runScratch(s *Scratch, seconds int) (peak int32, most int) {
	l, r := make([]int32, 64), make([]int32, 64)
	for range seconds * sr / 64 {
		clear(l)
		clear(r)
		s.Process(l, r)
		for i := range l {
			peak = max(peak, abs32(l[i]), abs32(r[i]))
		}
		n := 0
		for k := range s.slots {
			if s.slots[k].play {
				n++
			}
		}
		most = max(most, n)
	}
	return
}

func abs32(v int32) int32 {
	if v < 0 {
		return -v
	}
	return v
}

const scratchTestCap = 20000 // far under one hit's peak, so every sounding slot would sit at the cap on its own

// SetCap caps the peak of what the effect adds: with several scratches sounding at once their sum, not each one, stays under it.
func TestScratchCapLimitsTheSumOfOverlappingSlots(t *testing.T) {
	s := NewScratch(sr, 5, 0.001, 2, 1, RPM33) // one birth in about 1000 s: only the forced ones sound
	s.SetCap(scratchTestCap)
	for k := range scratchSlots {
		s.born()
		s.slots[k].count = int32(1 + 100*k) // the first hits within 12 ms of each other
	}
	peak, most := runScratch(s, 30)
	if most < 2 {
		t.Fatalf("only %d slots ever sounded together: the test does not overlap scratches", most)
	}
	if peak > scratchTestCap {
		t.Errorf("with up to %d slots sounding the scratch added a peak of %d over the cap of %d", most, peak, scratchTestCap)
	}
	if peak != scratchTestCap {
		t.Errorf("the cap never bound (peak %d of %d): the test is not at its limit", peak, scratchTestCap)
	}
}

// One slot alone is capped as before: it reaches the cap and not past it.
func TestScratchCapOnOneSlotAlone(t *testing.T) {
	s := NewScratch(sr, 5, 0.001, 2, 1, RPM33) // one birth in about 1000 s: only the forced one sounds
	s.SetCap(scratchTestCap)
	s.born()
	peak, most := runScratch(s, 20)
	if most != 1 {
		t.Fatalf("%d slots sounded together, want exactly 1", most)
	}
	if peak != scratchTestCap {
		t.Errorf("one slot's peak is %d, want the cap %d", peak, scratchTestCap)
	}
}
