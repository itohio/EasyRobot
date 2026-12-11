package noise

import "testing"

func abs32(v int32) int32 {
	if v < 0 {
		return -v
	}
	return v
}

const scratchTestCap = 20000 // far under a hit's peak

// SetCap caps the peak of what the effect adds: a hit reaches the cap and not past it.
func TestScratchCapLimitsAHitsPeak(t *testing.T) {
	s := NewScratch(sr, 5, 1, RPM33)
	s.SetCap(scratchTestCap)
	var peak int32
	for _, h := range hitsOf(s, 4*sr) {
		peak = max(peak, h.peak)
	}
	if peak != scratchTestCap {
		t.Errorf("the scratch's peak is %d, want the cap %d", peak, scratchTestCap)
	}
}
