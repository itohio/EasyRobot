package noise

// handScratch returns a Scratch whose record side is parked (nothing is planned for 6 hours), with n 3-minute scratches born by hand,
// so a test hears scratches at once instead of waiting for a side's random plan.
func handScratch(seed uint32, scale float64, rpm RPM, n int) *Scratch {
	s := NewScratch(sr, seed, scale, rpm)
	s.sides = 1
	s.replan = false
	s.until = 1 << 30
	s.handBorn(n)
	return s
}

// handBorn starts n 3-minute scratches now, with the effect's width as it is.
func (s *Scratch) handBorn(n int) {
	for range n {
		s.born(PlannedScratch{Dur: 180 * sr, Gain: Q15One})
	}
}
