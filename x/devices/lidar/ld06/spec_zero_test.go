package ld06

import "testing"

// A packet whose start and end angle are equal (span 0) is valid: the span must not come out as -1e-15 (an FMA fused
// into end - start on arm64) and turn into 360.
func TestDecodeAPacketWhoseStartAndEndAreEqual(t *testing.T) {
	defer deadline(t)()
	for _, a := range []uint16{0, 5000, 23031, 35999} {
		if consumed, dist, _ := decodeOne(t, specPacket(3600, a, a, 500)); len(dist) != 12 || consumed != 47 {
			t.Errorf("start = end = %d: consumed %d, %d points, want the packet decoded", a, consumed, len(dist))
		}
	}
}
