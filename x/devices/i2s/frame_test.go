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
	bad := []Config{
		{SampleRate: 48000, BlockFrames: 0},
		{SampleRate: 48000, BlockFrames: MaxBlockFrames + 1},
		{BlockFrames: 64}, // no sample rate
	}
	for _, c := range bad {
		if err := c.Validate(); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("%+v: err = %v, want ErrInvalidValue", c, err)
		}
	}
}

// The RAM loop's pass-through gain is Q14: unity is 1<<14, and the range reaches +6 dB (x2.0) and beyond.
const passUnity = 1 << 14

// passOne runs one sample word through the pass loop at gain g (Q14) and returns the 24-bit sample that comes out.
func passOne(sample int32, g int32) int32 {
	var rx, tx [MaxBlockFrames * 2]uint32
	rx[0], rx[1] = uint32(sample)<<8|0x5A, uint32(sample)<<8
	i2sPassBlock(&rx, &tx, 2, g)
	if tx[0]&0xFF != 0 || tx[0] != tx[1] { // the low byte stays clear, and both channels carry the same sample
		return 1 << 30
	}
	return int32(tx[0]) >> 8
}

// A known L/R pattern in, the same pattern out, frame for frame, low byte cleared; a lower gain scales both channels and keeps their signs.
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
	i2sPassBlock(&rx, &tx, words, passUnity)
	for i := 0; i < words; i += 2 {
		if int32(tx[i])>>8 != left[i/2] || int32(tx[i+1])>>8 != right[i/2] || tx[i]&0xFF != 0 || tx[i+1]&0xFF != 0 {
			t.Fatalf("plain copy, frame %d: %08x %08x", i/2, tx[i], tx[i+1])
		}
	}
	i2sPassBlock(&rx, &tx, words, passUnity/2)
	for i := 0; i < words; i += 2 {
		for k, want := range []int32{left[i/2] / 2, right[i/2] / 2} {
			if d := int32(tx[i+k])>>8 - want; d < -300 || d > 300 {
				t.Fatalf("half gain, word %d: got %d want about %d", i+k, int32(tx[i+k])>>8, want)
			}
		}
	}
}

// Unity is a copy: every 24-bit sample comes out as it went in, full scale and the extremes included.
func TestPassUnityIsBitExact(t *testing.T) {
	samples := []int32{0, 1, -1, 255, -256, 12345678 & 0x7FFFFF, -8388608, 8388607, 8388352, -8388607, 4194304, -4194305}
	for i := int32(0); i < 4096; i++ {
		samples = append(samples, i*2047-4194304, 8388607-i*3, -8388608+i*5)
	}
	for _, v := range samples {
		if got := passOne(v, passUnity); got != v {
			t.Fatalf("unity: %d came out as %d", v, got)
		}
	}
}

// +6 dB doubles the level and the loop saturates at the 24-bit limits: it never wraps to the other sign.
func TestPassPlusSixDBSaturatesAndNeverWraps(t *testing.T) {
	const gain = 2 * passUnity
	for _, c := range []struct{ in, want int32 }{
		{1000000, 2000000}, {-1000000, -2000000}, {4194303, 8388606 &^ 0xFF}, {0, 0},
		{4194304, 8388607 &^ 0xFF}, {8388607, 8388607 &^ 0xFF}, {8388352, 8388607 &^ 0xFF}, {5000000, 8388607 &^ 0xFF},
		{-4194304, -8388608}, {-4194305, -8388608}, {-8388608, -8388608}, {-8000000, -8388608},
	} {
		got := passOne(c.in, gain)
		if d := got - c.want; d < -512 || d > 512 { // within two 16-bit steps: the loop truncates the input to 16 bits, and x2.0 doubles the step
			t.Errorf("x2.0: %d came out as %d, want about %d", c.in, got, c.want)
		}
		if (c.in > 0) != (got > 0) && c.in != 0 {
			t.Errorf("x2.0: %d changed sign: %d", c.in, got)
		}
	}
	for v := int32(-8388608); v < 8388608; v += 997 { // monotonic and never of the wrong sign
		if got := passOne(v, gain); (v > 0 && got < 0) || (v < 0 && got > 0) {
			t.Fatalf("x2.0: %d came out as %d", v, got)
		}
	}
}

// -12 dB (x0.25) is the result the Q15 loop gave: the same 16-bit arithmetic, within 1 LSB of it.
func TestPassMinusTwelveDBIsWhatQ15Gave(t *testing.T) {
	for v := int32(-8388608); v < 8388608; v += 331 {
		w := uint32(v) << 8
		old := int32(uint32(int32(w)>>16*(1<<13)>>15)<<16) >> 8 // the Q15 loop's formula at x0.25
		got := passOne(v, passUnity/4)
		if d := got - old; d < -256 || d > 256 { // 1 LSB of the loop's 16-bit resolution is 256 24-bit counts
			t.Fatalf("x0.25: %d came out as %d, the Q15 loop gave %d", v, got, old)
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
