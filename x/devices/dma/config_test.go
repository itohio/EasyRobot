package dma

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

// The control word's DATA_SIZE field is bits 3:2 (RP2040 datasheet 2.5.7, CH0_CTRL_TRIG): 0 is a byte, 1 a halfword, 2 a word, 3 is reserved.
const dataSizeMask = 0xC

func TestWithSizeSetsTheDataSizeField(t *testing.T) {
	for _, tc := range []struct {
		size Size
		want Config
	}{{Size8, 0 << 2}, {Size16, 1 << 2}, {Size32, 2 << 2}} {
		got, err := Config(0).WithSize(tc.size)
		if err != nil || got != tc.want {
			t.Errorf("WithSize(%d) on an empty word: %#x, %v; want %#x", tc.size, got, err, tc.want)
		}
	}
}

// Only bits 3:2 change: a word that is all ones but for another size keeps every other bit, and the old size is replaced, not or-ed in.
func TestWithSizeReplacesTheOldSizeAndKeepsEveryOtherBit(t *testing.T) {
	for _, tc := range []struct {
		size Size
		bits Config
	}{{Size8, 0}, {Size16, 1 << 2}, {Size32, 2 << 2}} {
		old := Config(0xFFFFFFFF)
		got, err := old.WithSize(tc.size)
		want := old&^dataSizeMask | tc.bits
		if err != nil || got != want {
			t.Errorf("WithSize(%d) on all ones: %#x, %v; want %#x", tc.size, got, err, want)
		}
	}
}

// 3 is the reserved encoding: not a size, so it is refused and the word is returned as it was.
func TestWithSizeRefusesTheReservedEncoding(t *testing.T) {
	old := Config(0x1234)
	got, err := old.WithSize(Size(3))
	if !errors.Is(err, devices.ErrInvalidValue) || got != old {
		t.Errorf("WithSize(3): %#x, %v", got, err)
	}
}

func TestSizeIsTheBytesOfOneTransfer(t *testing.T) {
	for _, tc := range []struct {
		size  Size
		bytes uint32
	}{{Size8, 1}, {Size16, 2}, {Size32, 4}} {
		if got := tc.size.Bytes(); got != tc.bytes {
			t.Errorf("Size(%d).Bytes() = %d, want %d", tc.size, got, tc.bytes)
		}
	}
}

func TestWithSizeAllocatesNothing(t *testing.T) {
	var sink Config
	if n := testing.AllocsPerRun(100, func() { sink, _ = sink.WithSize(Size16) }); n != 0 {
		t.Errorf("%v allocations", n)
	}
}
