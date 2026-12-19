package dma

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// The ring is two fields of the control word (RP2040 datasheet 2.5.7, CH0_CTRL_TRIG): RING_SIZE, bits 9:6, is the log2 of the wrapped
// region in bytes (0 is no ring); RING_SEL, bit 10, picks the address that wraps (0 read, 1 write).
const (
	ringSizeMask = 0xF << 6
	ringSelBit   = 1 << 10
)

func TestWithRingSetsSizeBitsAndSide(t *testing.T) {
	for _, tc := range []struct {
		side Side
		bits uint
		want Config
	}{
		{RingRead, 1, 1 << 6},
		{RingWrite, 1, 1<<6 | ringSelBit},
		{RingWrite, 12, 12<<6 | ringSelBit}, // the Tufty capture: a 2^12-byte write ring
		{RingRead, 15, 15 << 6},             // the widest the field holds
	} {
		got, err := Config(0).WithRing(tc.side, tc.bits)
		if err != nil || got != tc.want {
			t.Errorf("WithRing(%d, %d): %#x, %v; want %#x", tc.side, tc.bits, got, err, tc.want)
		}
	}
}

// A word that had the other side and another size gets the new ones, and no other bit moves.
func TestWithRingReplacesTheOldRingAndKeepsEveryOtherBit(t *testing.T) {
	old := Config(0xFFFFFFFF)
	got, err := old.WithRing(RingRead, 4)
	want := old&^(ringSizeMask|ringSelBit) | 4<<6
	if err != nil || got != want {
		t.Errorf("read ring of 2^4 on all ones: %#x, %v; want %#x", got, err, want)
	}
	got, err = Config(0).WithRing(RingWrite, 9)
	if err != nil || got&^(ringSizeMask|ringSelBit) != 0 {
		t.Errorf("a ring touched a bit outside its two fields: %#x, %v", got, err)
	}
}

// Zero bits is no ring (the field's value 0): either side, the field and the select bit both clear.
func TestWithRingZeroBitsTurnsTheRingOff(t *testing.T) {
	on, _ := Config(0x21).WithRing(RingWrite, 12)
	off, err := on.WithRing(RingWrite, 0)
	if err != nil || off != Config(0x21) {
		t.Errorf("ring off: %#x, %v; want 0x21", off, err)
	}
}

// 16 does not fit the four bits and the reserved side values are not sides: refused, the word returned as it was.
func TestWithRingRefusesWhatTheFieldCannotHold(t *testing.T) {
	old := Config(0x1234)
	for _, tc := range []struct {
		side Side
		bits uint
	}{{RingRead, 16}, {RingWrite, 31}, {Side(2), 4}} {
		got, err := old.WithRing(tc.side, tc.bits)
		if !errors.Is(err, devices.ErrInvalidValue) || got != old {
			t.Errorf("WithRing(%d, %d): %#x, %v", tc.side, tc.bits, got, err)
		}
	}
}

func TestRingBytesIsTwoToTheBits(t *testing.T) {
	for _, tc := range []struct{ bits, want uint32 }{{0, 0}, {1, 2}, {12, 4096}, {15, 32768}} {
		if got := RingBytes(uint(tc.bits)); got != tc.want {
			t.Errorf("RingBytes(%d) = %d, want %d", tc.bits, got, tc.want)
		}
	}
}

func TestWithRingAllocatesNothing(t *testing.T) {
	var sink Config
	if n := testing.AllocsPerRun(100, func() { sink, _ = sink.WithRing(RingWrite, 12) }); n != 0 {
		t.Errorf("%v allocations", n)
	}
}
