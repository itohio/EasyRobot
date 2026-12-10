package noise

import "testing"

// The scratch births' cluster window is 1.5 s (72,000 samples at 48 kHz): a child offset is a Q15 fraction (up to 32767) times the window,
// which does not fit 32 bits (32767 x 72000 = 2.36e9 > 2^31). The offsets must still come out sorted and inside the window.
func TestClusterOffsetsDoNotOverflowOnALongWindow(t *testing.T) {
	for _, win := range []float64{0.06, 0.5, 1.5, 4, 20} {
		e := NewScratch(sr, 3, 1, 2, 0.5, RPM33)
		e.Apply(NewScratchParams(sr, 1, 2, 0.5, 0, RPM33, 0.5, 1, 0, 0))
		e.Apply(ScratchParams{Events: NewEventParams(sr, 1, 2, 0.5, 0).WithCluster(sr, 10, win), Period: int32(sr * 60 / 33), LenSpan: 64, ProfMap: [4]uint8{0, 1, 2, 3}})
		limit := int32(win*sr) + 8
		for range 5000 {
			e.beginEvent()
			var prev int32
			for k := range e.nkids {
				off := e.kidOff[k]
				if off < 1 || off > limit || off < prev {
					t.Fatalf("window %.2f s: child %d of %d at %d samples after the parent (previous %d, window %d): overflow", win, k, e.nkids, off, prev, limit)
				}
				prev = off
			}
			e.inKid, e.nkids, e.kid = false, 0, 0
		}
	}
}
