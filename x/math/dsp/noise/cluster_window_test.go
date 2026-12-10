package noise

import "testing"

// A long cluster window (the dust's is 40 ms, the old scratch births' was 1.5 s = 72,000 samples at 48 kHz): a child offset is a Q15
// fraction (up to 32767) times the window, which does not fit 32 bits (32767 x 72000 = 2.36e9 > 2^31). The offsets must still come out
// sorted and inside the window.
func TestClusterOffsetsDoNotOverflowOnALongWindow(t *testing.T) {
	for _, win := range []float64{0.06, 0.5, 1.5, 4, 20} {
		e := NewDust(sr, 3, 1, 2, 0.5)
		e.Apply(NewEventParams(sr, 1, 2, 0.5, 0).WithCluster(sr, 10, win))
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
