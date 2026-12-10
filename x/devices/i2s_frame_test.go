package devices

import (
	"errors"
	"testing"
)

func TestI2SUnpackSignExtends24Bit(t *testing.T) {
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
	if n := I2SUnpack(dst, src); n != len(src) {
		t.Fatalf("I2SUnpack n = %d, want %d", n, len(src))
	}
	for i := range want {
		if dst[i] != want[i] {
			t.Errorf("I2SUnpack[%d] = %d, want %d", i, dst[i], want[i])
		}
	}
}

func TestI2SPackSaturatesAndLeavesLowByteZero(t *testing.T) {
	src := []int32{0, 1, -1, 8388607, -8388608, 8388608, -8388609, 1 << 30, -1 << 30}
	want := []uint32{0, 0x100, 0xFFFFFF00, 0x7FFFFF00, 0x80000000, 0x7FFFFF00, 0x80000000, 0x7FFFFF00, 0x80000000}
	dst := make([]uint32, len(src))
	if n := I2SPack(dst, src); n != len(src) {
		t.Fatalf("I2SPack n = %d, want %d", n, len(src))
	}
	for i := range want {
		if dst[i] != want[i] {
			t.Errorf("I2SPack[%d] = %#08x, want %#08x", i, dst[i], want[i])
		}
	}
}

func TestI2SPackUnpackRoundTrip(t *testing.T) {
	for _, v := range []int32{0, 1, -1, 12345, -12345, 8388607, -8388608} {
		var w [1]uint32
		var s [1]int32
		I2SPack(w[:], []int32{v})
		I2SUnpack(s[:], w[:])
		if s[0] != v {
			t.Errorf("round trip %d -> %#08x -> %d", v, w[0], s[0])
		}
	}
}

func TestI2SPackUnpackStopAtShorterSlice(t *testing.T) {
	if n := I2SUnpack(make([]int32, 2), make([]uint32, 5)); n != 2 {
		t.Errorf("I2SUnpack short dst n = %d, want 2", n)
	}
	if n := I2SPack(make([]uint32, 5), make([]int32, 3)); n != 3 {
		t.Errorf("I2SPack short src n = %d, want 3", n)
	}
}

func TestI2SSplitJoinKeepLeftFirst(t *testing.T) {
	// Frame i is word 2i (left) then word 2i+1 (right).
	frames := []uint32{0x11000000, 0x22000000, 0x33000000, 0x44000000, 0x55000000, 0x66000000}
	left := make([]int32, 3)
	right := make([]int32, 3)
	if n := I2SSplit(left, right, frames); n != 3 {
		t.Fatalf("I2SSplit n = %d, want 3", n)
	}
	wantL := []int32{0x110000, 0x330000, 0x550000}
	wantR := []int32{0x220000, 0x440000, 0x660000}
	for i := range wantL {
		if left[i] != wantL[i] || right[i] != wantR[i] {
			t.Errorf("frame %d: L,R = %#x,%#x want %#x,%#x", i, left[i], right[i], wantL[i], wantR[i])
		}
	}
	out := make([]uint32, 6)
	if n := I2SJoin(out, left, right); n != 3 {
		t.Fatalf("I2SJoin n = %d, want 3", n)
	}
	for i := range frames {
		if out[i] != frames[i] {
			t.Errorf("I2SJoin[%d] = %#08x, want %#08x", i, out[i], frames[i])
		}
	}
}

func TestI2SClockDividerAt125MHz(t *testing.T) {
	cases := []struct {
		rate     uint32
		wantDiv  uint32 // 16.8 fixed point: sys / (512 * rate)
		maxErrPm uint32 // allowed rate error, parts per million
	}{
		{48000, 1302, 100},
		{44100, 1417, 200},
		{96000, 651, 200},
	}
	for _, c := range cases {
		div, err := I2SClockDivider(125_000_000, c.rate)
		if err != nil {
			t.Fatalf("rate %d: %v", c.rate, err)
		}
		if div != c.wantDiv {
			t.Errorf("rate %d: div = %d (%d.%d), want %d", c.rate, div, div>>8, div&0xFF, c.wantDiv)
		}
		got := I2SActualRate(125_000_000, div)
		diff := int64(got) - int64(c.rate)
		if diff < 0 {
			diff = -diff
		}
		if ppm := uint32(diff * 1_000_000 / int64(c.rate)); ppm > c.maxErrPm {
			t.Errorf("rate %d: actual %d Hz is %d ppm off, allowed %d", c.rate, got, ppm, c.maxErrPm)
		}
	}
}

func TestI2SClockDividerRejectsImpossibleRates(t *testing.T) {
	for _, rate := range []uint32{0, 500_000, 1} {
		if _, err := I2SClockDivider(125_000_000, rate); !errors.Is(err, ErrInvalidValue) {
			t.Errorf("rate %d: err = %v, want ErrInvalidValue", rate, err)
		}
	}
}

func TestI2SConfigValidate(t *testing.T) {
	good := DefaultI2SConfig()
	if err := good.Validate(); err != nil {
		t.Fatalf("default config: %v", err)
	}
	if good.SampleRate != 48000 {
		t.Errorf("default rate = %d, want 48000", good.SampleRate)
	}
	bad := []I2SConfig{
		{SampleRate: 0, BlockFrames: 64},
		{SampleRate: 48000, BlockFrames: 0},
		{SampleRate: 48000, BlockFrames: I2SMaxBlockFrames + 1},
	}
	for _, c := range bad {
		if err := c.Validate(); !errors.Is(err, ErrInvalidValue) {
			t.Errorf("%+v: err = %v, want ErrInvalidValue", c, err)
		}
	}
}

func TestI2SRealignLeftJustifiedRecoversTheSamplesAcrossBlocks(t *testing.T) {
	// A left-justified ADC sends 24 bits MSB first from the LRCK edge, left on LRCK high, then
	// zeros. The port reads with I2S timing, one BCK late: each raw word is the slot's bits 1..31
	// plus the first bit of the next slot.
	left := []int32{100000, -200000, 300000, -4000000, 5000000, -6, 7, -8388608}
	right := []int32{-1, 2, -3, 4, -5, 6000000, -7000000, 8388607}
	slot := func(v int32) uint32 { return uint32(v) << 8 } // the 32 bits of one slot
	// The stream: frame k is [low slot (right of the previous ADC frame), high slot (left)].
	var slots []uint32
	slots = append(slots, 0) // the right word of an ADC frame before the first
	for k := range left {
		slots = append(slots, slot(left[k]), slot(right[k])) // high (left) then the next low (right)
	}
	slots = append(slots, 0) // padding so the raw words below have a next slot
	raw := make([]uint32, len(slots)-1)
	for j := range raw {
		raw[j] = slots[j]<<1 | slots[j+1]>>31
	}
	// raw[0] is the low slot, raw[1] left(0), raw[2] right(0), ...: 2 blocks of 8 words.
	var carry [2]uint32
	var got []int32
	for blk := 0; blk < 2; blk++ {
		b := append([]uint32(nil), raw[blk*8:blk*8+8]...)
		I2SRealignLeftJustified(b, &carry)
		for _, w := range b {
			got = append(got, int32(w)>>8)
		}
	}
	// got[2i], got[2i+1] = left, right of ADC frame i-1 shifted by the first block's missing history:
	// frame i of the output is (left[i-1], right[i-1]) for i >= 1.
	for i := 1; i < 8; i++ {
		if got[2*i] != left[i-1] || got[2*i+1] != right[i-1] {
			t.Errorf("frame %d = (%d, %d), want (%d, %d)", i, got[2*i], got[2*i+1], left[i-1], right[i-1])
		}
	}
}

func TestI2SRealignLeftJustifiedDoesNotAllocate(t *testing.T) {
	// It runs on the audio core, which must never allocate (a heap allocation there
	// ends in a garbage collection on the wrong core's stack: a hard fault).
	block := make([]uint32, 128)
	var carry [2]uint32
	if n := testing.AllocsPerRun(100, func() { I2SRealignLeftJustified(block, &carry) }); n != 0 {
		t.Errorf("%v allocations per call, want 0", n)
	}
}

func TestADroppedBlockPairHasItsTransmitTwinClearedNotReplayed(t *testing.T) {
	var tx [2][I2SMaxBlockFrames * 2]uint32
	fill := func() {
		for b := range tx {
			for i := range tx[b][:128] {
				tx[b][i] = 0xAAAAAA00 + uint32(b)
			}
		}
	}
	// on time: the newest block is the next one (done-taken == 1), or none is waiting: nothing dropped
	fill()
	if n := i2sDropMissed(&tx, 128, 7, 8); n != 0 || tx[0][0] != 0xAAAAAA00 || tx[1][0] != 0xAAAAAA01 {
		t.Errorf("on time: dropped %d", n)
	}
	// late by one block: blocks 7 and 8 finished, 9 is the newest done-1 == 8: block 7 is dropped, its twin (7&1 = 1) is cleared
	fill()
	if n := i2sDropMissed(&tx, 128, 7, 9); n != 1 {
		t.Fatalf("dropped %d pairs, want exactly 1", n)
	}
	for _, w := range tx[1][:128] {
		if w != 0 {
			t.Fatal("the dropped block's transmit twin was not cleared")
		}
	}
	if tx[0][0] != 0xAAAAAA00 {
		t.Error("the newest block's twin must be left for the caller to fill, not touched here")
	}
	// late by three: three pairs dropped, both buffers cleared; the counter wraps
	fill()
	if n := i2sDropMissed(&tx, 128, 0xFFFFFFFF, 3); n != 3 {
		t.Errorf("wrapped: dropped %d, want 3", n)
	}
	if tx[0][0] != 0 || tx[1][0] != 0 {
		t.Error("wrapped: twins not cleared")
	}
	// the words past the block length are never touched
	fill()
	tx[0][200], tx[1][200] = 7, 7
	i2sDropMissed(&tx, 128, 0, 4)
	if tx[0][200] != 7 || tx[1][200] != 7 {
		t.Error("cleared past the block length")
	}
}

// Recovery drops whole blocks only: the next block returned is the newest finished one, its DMA channel parity matches, and the words
// skipped are a multiple of the (even) block length, so the transmit/receive word parity never changes.
func TestI2SRecoverKeepsWordParity(t *testing.T) {
	const words = 128
	for _, taken := range []uint32{0, 1, 5, 0xFFFFFFFE, 0xFFFFFFFF} {
		for d := uint32(0); d < 9; d++ {
			done := taken + d
			next, dropped := i2sRecover(taken, done)
			if d <= 1 {
				if next != taken || dropped != 0 {
					t.Fatalf("on time (taken %d done %d): got next %d dropped %d", taken, done, next, dropped)
				}
				continue
			}
			if next != done-1 || dropped != d-1 {
				t.Fatalf("taken %d done %d: next %d dropped %d", taken, done, next, dropped)
			}
			if next&1 != (done-1)&1 {
				t.Fatalf("returned block %d is not on the newest block's DMA channel", next)
			}
			if (dropped*words)%2 != 0 || (next-taken)*words%2 != 0 {
				t.Fatalf("odd number of words skipped")
			}
		}
	}
}

func TestI2SSkewParity(t *testing.T) {
	for off, odd := range map[int32]bool{I2STXLead: false, I2STXLead + 1: true, I2STXLead - 1: true, I2STXLead + 128: false, I2STXLead - 2: false, 123: false, 124: true} {
		if got := I2SSkewOdd(off); got != odd {
			t.Errorf("offset %d: odd = %v, want %v", off, got, odd)
		}
	}
	if I2SSkew(I2STXLead) != 0 {
		t.Error("in-step port must have skew 0")
	}
}

// The RAM loop's pass-through: a known L/R pattern in, the same pattern out, frame for frame; the left-justified path matches
// I2SRealignLeftJustified exactly (same carry, across blocks), so a flash write neither swaps nor shifts the channels.
func TestI2SPassBlockKeepsLeftAndRight(t *testing.T) {
	const words = 128
	slot := func(v int32) uint32 { return uint32(v) << 8 }
	frames := 3 * words / 2
	left := make([]int32, frames)
	right := make([]int32, frames)
	for i := range left {
		left[i] = int32(1000000 + 17*i) // distinct, positive: left
		right[i] = int32(-2000000 - 13*i)
	}
	// raw left-justified stream as in the realign test: [right of the frame before, left0, right0, left1, ...]
	slots := []uint32{0}
	for k := range left {
		slots = append(slots, slot(left[k]), slot(right[k]))
	}
	slots = append(slots, 0)
	raw := make([]uint32, len(slots)-1)
	for j := range raw {
		raw[j] = slots[j]<<1 | slots[j+1]>>31
	}
	var carryRef, carryGot [2]uint32
	var rx, tx [I2SMaxBlockFrames * 2]uint32
	for blk := 0; blk < 3; blk++ {
		ref := append([]uint32(nil), raw[blk*words:(blk+1)*words]...)
		I2SRealignLeftJustified(ref, &carryRef)
		copy(rx[:], raw[blk*words:(blk+1)*words])
		i2sPassBlock(&rx, &tx, &carryGot, words, true, 1<<15)
		for i := 0; i < words; i++ {
			if tx[i] != ref[i]&^0xFF {
				t.Fatalf("block %d word %d: got %08x, realign gives %08x", blk, i, tx[i], ref[i])
			}
		}
		if carryGot != carryRef {
			t.Fatalf("block %d: carry %v, realign leaves %v", blk, carryGot, carryRef)
		}
		for i := 0; i+1 < words; i += 2 { // even words are left, odd right, in every block
			f := blk*words/2 + i/2
			if f == 0 {
				continue // the frame before the first: no history
			}
			if l, r := int32(tx[i])>>8, int32(tx[i+1])>>8; l != left[f-1] || r != right[f-1] {
				t.Fatalf("block %d frame %d: (%d, %d), want (%d, %d)", blk, f, l, r, left[f-1], right[f-1])
			}
		}
	}
	// standard I2S receive: a plain copy, low byte cleared
	for i := 0; i < words; i += 2 {
		rx[i], rx[i+1] = slot(left[i]), slot(right[i])|0x5A
	}
	i2sPassBlock(&rx, &tx, &carryGot, words, false, 1<<15)
	for i := 0; i < words; i += 2 {
		if int32(tx[i])>>8 != left[i] || int32(tx[i+1])>>8 != right[i] || tx[i]&0xFF != 0 || tx[i+1]&0xFF != 0 {
			t.Fatalf("plain copy, frame %d: %08x %08x", i/2, tx[i], tx[i+1])
		}
	}
	// half gain halves both channels, signs kept (16-bit resolution)
	i2sPassBlock(&rx, &tx, &carryGot, words, false, 1<<14)
	for i := 0; i < words; i += 2 {
		for k, want := range []int32{left[i] / 2, right[i] / 2} {
			if d := int32(tx[i+k])>>8 - want; d < -300 || d > 300 {
				t.Fatalf("half gain, word %d: got %d want about %d", i+k, int32(tx[i+k])>>8, want)
			}
		}
	}
}

func TestI2SBusyDecidesTheRearm(t *testing.T) {
	// CTRL bit 24 is BUSY: a running channel must not be re-armed.
	for ctrl, busy := range map[uint32]bool{0: false, 1 << 24: true, 1<<24 | 1: true, 1<<23 | 1<<25: false, 0xFEFFFFFF: false} {
		if got := i2sBusy(ctrl); got != busy {
			t.Errorf("ctrl %08x: busy = %v, want %v", ctrl, got, busy)
		}
	}
}
