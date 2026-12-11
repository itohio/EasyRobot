package i2s

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
)

func TestUnpackSignExtends24Bit(t *testing.T) {
	// A 24-bit sample sits in the top 24 bits of the 32-bit slot; the low
	// byte is whatever the converter sends after its data bits.
	src := []uint32{
		0x7FFFFF00, // +max
		0x80000000, // -max-1 (-8388608)
		0xFFFFFF00, // -1
		0x00000100, // +1
		0x000000FF, // low byte only: 0
		0x12345678, // low byte ignored
	}
	want := []int32{8388607, -8388608, -1, 1, 0, 0x123456}
	dst := make([]int32, len(src))
	if n := Unpack(dst, src); n != len(src) {
		t.Fatalf("Unpack n = %d, want %d", n, len(src))
	}
	for i := range want {
		if dst[i] != want[i] {
			t.Errorf("Unpack[%d] = %d, want %d", i, dst[i], want[i])
		}
	}
}

func TestPackSaturatesAndLeavesLowByteZero(t *testing.T) {
	src := []int32{0, 1, -1, 8388607, -8388608, 8388608, -8388609, 1 << 30, -1 << 30}
	want := []uint32{0, 0x100, 0xFFFFFF00, 0x7FFFFF00, 0x80000000, 0x7FFFFF00, 0x80000000, 0x7FFFFF00, 0x80000000}
	dst := make([]uint32, len(src))
	if n := Pack(dst, src); n != len(src) {
		t.Fatalf("Pack n = %d, want %d", n, len(src))
	}
	for i := range want {
		if dst[i] != want[i] {
			t.Errorf("Pack[%d] = %#08x, want %#08x", i, dst[i], want[i])
		}
	}
}

func TestPackUnpackRoundTrip(t *testing.T) {
	for _, v := range []int32{0, 1, -1, 12345, -12345, 8388607, -8388608} {
		var w [1]uint32
		var s [1]int32
		Pack(w[:], []int32{v})
		Unpack(s[:], w[:])
		if s[0] != v {
			t.Errorf("round trip %d -> %#08x -> %d", v, w[0], s[0])
		}
	}
}

func TestPackUnpackStopAtShorterSlice(t *testing.T) {
	if n := Unpack(make([]int32, 2), make([]uint32, 5)); n != 2 {
		t.Errorf("Unpack short dst n = %d, want 2", n)
	}
	if n := Pack(make([]uint32, 5), make([]int32, 3)); n != 3 {
		t.Errorf("Pack short src n = %d, want 3", n)
	}
}

func TestSplitJoinKeepLeftFirst(t *testing.T) {
	// Frame i is word 2i (left) then word 2i+1 (right).
	frames := []uint32{0x11000000, 0x22000000, 0x33000000, 0x44000000, 0x55000000, 0x66000000}
	left := make([]int32, 3)
	right := make([]int32, 3)
	if n := Split(left, right, frames); n != 3 {
		t.Fatalf("Split n = %d, want 3", n)
	}
	wantL := []int32{0x110000, 0x330000, 0x550000}
	wantR := []int32{0x220000, 0x440000, 0x660000}
	for i := range wantL {
		if left[i] != wantL[i] || right[i] != wantR[i] {
			t.Errorf("frame %d: L,R = %#x,%#x want %#x,%#x", i, left[i], right[i], wantL[i], wantR[i])
		}
	}
	out := make([]uint32, 6)
	if n := Join(out, left, right); n != 3 {
		t.Fatalf("Join n = %d, want 3", n)
	}
	for i := range frames {
		if out[i] != frames[i] {
			t.Errorf("Join[%d] = %#08x, want %#08x", i, out[i], frames[i])
		}
	}
}

func TestConfigValidate(t *testing.T) {
	good := DefaultConfig()
	if err := good.Validate(); err != nil {
		t.Fatalf("default config: %v", err)
	}
	if good.Clock != RowD || good.Clock.FSHz() != 48046.875 {
		t.Errorf("default clock %+v (fs %v), want RowD, 48046.875 Hz", good.Clock, good.Clock.FSHz())
	}
	bad := []Config{
		{Clock: RowB, BlockFrames: 0},
		{Clock: RowB, BlockFrames: MaxBlockFrames + 1},
		{BlockFrames: 64}, // no clock
		{Clock: Clock{SysHz: 200_000_000, Div: 8, MCLKCycles: 2, BCKCycles: 9}, BlockFrames: 64}, // MCLK is not 256 fs
	}
	for _, c := range bad {
		if err := c.Validate(); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%+v: err = %v, want ErrInvalidValue", c, err)
		}
	}
}

// The RAM loop's pass-through: a known L/R pattern in, the same pattern out, frame for frame, low byte cleared; a lower gain scales
// both channels and keeps their signs.
func TestPassBlockKeepsLeftAndRight(t *testing.T) {
	const words = 128
	slot := func(v int32) uint32 { return uint32(v) << 8 }
	var rx, tx [MaxBlockFrames * 2]uint32
	left := make([]int32, words/2)
	right := make([]int32, words/2)
	for i := range left {
		left[i] = int32(1000000 + 17*i) // distinct, positive: left
		right[i] = int32(-2000000 - 13*i)
		rx[2*i], rx[2*i+1] = slot(left[i]), slot(right[i])|0x5A
	}
	i2sPassBlock(&rx, &tx, words, 1<<15)
	for i := 0; i < words; i += 2 {
		if int32(tx[i])>>8 != left[i/2] || int32(tx[i+1])>>8 != right[i/2] || tx[i]&0xFF != 0 || tx[i+1]&0xFF != 0 {
			t.Fatalf("plain copy, frame %d: %08x %08x", i/2, tx[i], tx[i+1])
		}
	}
	i2sPassBlock(&rx, &tx, words, 1<<14)
	for i := 0; i < words; i += 2 {
		for k, want := range []int32{left[i/2] / 2, right[i/2] / 2} {
			if d := int32(tx[i+k])>>8 - want; d < -300 || d > 300 {
				t.Fatalf("half gain, word %d: got %d want about %d", i+k, int32(tx[i+k])>>8, want)
			}
		}
	}
}

func TestBusyDecidesTheRearm(t *testing.T) {
	// CTRL bit 24 is BUSY: a running channel must not be re-armed.
	for ctrl, busy := range map[uint32]bool{0: false, 1 << 24: true, 1<<24 | 1: true, 1<<23 | 1<<25: false, 0xFEFFFFFF: false} {
		if got := i2sBusy(ctrl); got != busy {
			t.Errorf("ctrl %08x: busy = %v, want %v", ctrl, got, busy)
		}
	}
}

func TestFirstLowByteWordFindsTheFirstWordThatWasNotReadWhole(t *testing.T) {
	clean := []uint32{0x12345600, 0xFFFFFF00, 0x80000000, 0}
	if i, w, found := firstLowByteWord(clean); found {
		t.Errorf("clean block: found word %d = %#x", i, w)
	}
	bad := []uint32{0x12345600, 0x7FFFFF80, 0x000000FF, 0x00000001} // the word at 0 is clean; a one at the top of the low byte counts
	if i, w, found := firstLowByteWord(bad); !found || i != 1 || w != 0x7FFFFF80 {
		t.Errorf("index %d word %#x found %v, want index 1 word 0x7fffff80", i, w, found)
	}
	if _, _, found := firstLowByteWord(nil); found {
		t.Error("empty block: found a word")
	}
}

func TestFifoStallsReadsTheRightBitsOfTheRightMachine(t *testing.T) {
	for _, c := range []struct {
		fdebug, sm uint32
		tx, rx     bool
	}{
		{0, 0, false, false},
		{1 << 24, 0, true, false},  // TXSTALL of machine 0
		{1 << 0, 0, false, true},   // RXSTALL of machine 0
		{1 << 25, 0, false, false}, // machine 1's transmit stall is not machine 0's
		{1 << 1, 0, false, false},  // nor its receive stall
		{1<<25 | 1<<1, 1, true, true},
		{1<<16 | 1<<8, 0, false, false}, // TXOVER and RXUNDER are not stalls
		{0xFFFFFFFF, 0, true, true},
	} {
		if tx, rx := fifoStalls(c.fdebug, c.sm); tx != c.tx || rx != c.rx {
			t.Errorf("fdebug %#x machine %d: tx %v rx %v, want %v %v", c.fdebug, c.sm, tx, rx, c.tx, c.rx)
		}
	}
}
