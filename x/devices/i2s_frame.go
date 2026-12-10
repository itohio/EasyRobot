package devices

import "fmt"

// Slot words carry a 24-bit two's-complement sample in their top 24 bits.
// The low byte is ignored on receive and zero on transmit.

const (
	i2sSampleMax = 1<<(I2SSampleBits-1) - 1
	i2sSampleMin = -1 << (I2SSampleBits - 1)
	i2sSlotShift = I2SSlotBits - I2SSampleBits
)

// I2SUnpack converts slot words to sign-extended 24-bit samples and returns
// the number converted, the shorter of the two slices.
func I2SUnpack(dst []int32, src []uint32) int {
	n := min(len(dst), len(src))
	for i := range n {
		dst[i] = int32(src[i]) >> i2sSlotShift
	}
	return n
}

// I2SPack converts samples to slot words, saturating to 24 bits, and returns
// the number converted, the shorter of the two slices.
func I2SPack(dst []uint32, src []int32) int {
	n := min(len(dst), len(src))
	for i := range n {
		dst[i] = uint32(clampI2S(src[i])) << i2sSlotShift
	}
	return n
}

// I2SSplit unpacks interleaved frames (left word, right word, ...) into two
// channel slices and returns the number of frames converted.
func I2SSplit(left, right []int32, frames []uint32) int {
	n := min(len(left), len(right), len(frames)/2)
	for i := range n {
		left[i] = int32(frames[2*i]) >> i2sSlotShift
		right[i] = int32(frames[2*i+1]) >> i2sSlotShift
	}
	return n
}

// I2SJoin packs two channel slices into interleaved frames, saturating to 24
// bits, and returns the number of frames converted.
func I2SJoin(frames []uint32, left, right []int32) int {
	n := min(len(left), len(right), len(frames)/2)
	for i := range n {
		frames[2*i] = uint32(clampI2S(left[i])) << i2sSlotShift
		frames[2*i+1] = uint32(clampI2S(right[i])) << i2sSlotShift
	}
	return n
}

func clampI2S(v int32) int32 {
	if v > i2sSampleMax {
		return i2sSampleMax
	}
	if v < i2sSampleMin {
		return i2sSampleMin
	}
	return v
}

// The port's state machines run at 512 times the sample rate: 64 BCK periods
// per frame at 8 state-machine clocks each, which also gives MCLK = 256 fs at
// two clocks per period.
const i2sClocksPerFrame = 512

// I2SClockDivider returns the state-machine clock divider, 16.8 fixed point,
// for sysHz and a sample rate: sysHz / (512 * rate), rounded. The result has
// at least 1.0 (256) and fits the 16.8 field.
func I2SClockDivider(sysHz, rate uint32) (uint32, error) {
	if rate == 0 {
		return 0, fmt.Errorf("i2s: sample rate 0: %w", ErrInvalidValue)
	}
	// sysHz/(512*rate) in 1/256 steps is sysHz/(2*rate).
	div := (uint64(sysHz) + uint64(rate)) / (2 * uint64(rate))
	if div < 256 || div > 0xFFFFFF {
		return 0, fmt.Errorf("i2s: %d Hz is out of reach at a %d Hz system clock: %w", rate, sysHz, ErrInvalidValue)
	}
	return uint32(div), nil
}

// I2SActualRate returns the sample rate the divider gives at sysHz.
func I2SActualRate(sysHz, div uint32) uint32 {
	if div == 0 {
		return 0
	}
	return uint32(uint64(sysHz) * 256 / (uint64(div) * i2sClocksPerFrame))
}

// I2SRealignLeftJustified turns a block of receive words read with I2S timing from a
// left-justified converter into the frames I2S would have delivered.
//
// Why it exists: the lofi pedal's PCM1802 board has its FMT0 pin open, which selects
// left-justified output (the MSB on the LRCK edge, LRCK high for the left channel),
// while the port's PIO program samples I2S-timed, one BCK after the LRCK edge. Read that
// way each word is one bit late. Strapping the board's FMT0 high would make the PCM1802
// send I2S and this function would not be needed (RXFormat I2SStandard); that strap is
// an offer to the board's owner and has not been done, so the port still realigns in
// software.
//
// What it does: sampled one BCK after the LRCK edge, each word lacks its first bit and
// ends in the first bit of the next slot; the word is rebuilt from the last bit of the
// word before it. Left is LRCK high, the odd slot, so the block is also shifted by one word:
// frame i is (left, right) of the ADC frame whose left word was the one before the
// right word. carry holds the two last raw words of the previous block (zero at the
// start) and is updated; the block is rewritten in place.
func I2SRealignLeftJustified(block []uint32, carry *[2]uint32) {
	n := len(block)
	if n == 0 {
		return
	}
	// No closure here: it ran on the audio core, and a closure that escapes allocates on
	// the heap, which that core must never touch.
	last2, last1 := carry[1], block[n-1]
	if n >= 2 {
		last2 = block[n-2]
	}
	for j := n - 1; j >= 2; j-- {
		block[j] = block[j-2]<<31 | block[j-1]>>1
	}
	if n >= 2 {
		block[1] = carry[1]<<31 | block[0]>>1
	}
	block[0] = carry[0]<<31 | carry[1]>>1
	carry[0], carry[1] = last2, last1
}

// i2sBusy reports whether a DMA channel is still running, from its control word (bit 24 BUSY). A channel must never be re-armed while
// it is: writing its read/write address and count restarts the block at an arbitrary word (an odd one swaps the channels). The service
// leaves a busy channel alone and counts the fault; Next then takes the drop path. In RAM because the flash-write loop uses it.
//
//go:section .ramfuncs
//go:noinline
func i2sBusy(ctrl uint32) bool { return ctrl&(1<<24) != 0 }

// i2sPassBlock is the pass-through the audio core's RAM loop runs while the flash is written: one received block, realigned like Next
// does (when lj) with the same carry, becomes the transmit block, frame for frame, so left stays left and the word offset stays even. The
// transmit words are the realigned receive words with the low byte cleared: the formats are the same, because I2SRealignLeftJustified
// delivers "the frames I2S would have delivered" and the PCM5102A takes I2S, which is what Next's callers already rely on (they split
// rx and join tx with I2SSplit/I2SJoin, no other conversion). gain is the clean signal's output gain, Q15; unity copies exactly, lower
// scales the sample at 16-bit resolution. It is for the RAM loop: no calls, no bounds-check failure paths (scripts/check-ramfuncs.sh).
//
//go:section .ramfuncs
//go:noinline
func i2sPassBlock(rx, tx *[I2SMaxBlockFrames * 2]uint32, carry *[2]uint32, words uint32, lj bool, gain int32) {
	if rx == nil || tx == nil || carry == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return
	}
	n := int(words) &^ 1 // whole frames
	p2, p1 := carry[0], carry[1]
	for i := 0; i < n && i < len(rx) && i < len(tx); i++ { // the length tests leave no bounds-check panic call either
		cur := rx[i]
		w := cur
		if lj {
			w = p2<<31 | p1>>1 // what I2SRealignLeftJustified makes of the raw words i-2 and i-1
			p2, p1 = p1, cur
		}
		w &^= 0xFF
		if gain != 1<<15 {
			w = uint32(int32(w)>>16*gain>>15) << 16 // 16-bit resolution: the product must fit 32 bits
		}
		tx[i] = w
	}
	if lj && n >= 2 {
		carry[0], carry[1] = p2, p1
	}
}

// I2STXLead is the offset, in words, of a port whose two directions are in step, measured as the words the data state machine has taken from the
// transmit FIFO minus the words it has put into the receive FIFO (the port's OffMin and OffMax; i2sProgress.offset makes it from the DMA
// progress and the FIFO levels). It is a constant of the program, derived here, not measured:
//
// The state machine pulls the next transmit word into its shift register (OSR) as the last bit of the word before leaves it (autopull), so
// while a word is on the wire the OSR holds it and the FIFO pop has already counted it. The matching receive word is pushed only when its
// last bit has been shifted in, which is after the pull of the next transmit word (the last OUT of a word is at clock 0 of its last BCK
// period, the last IN at clock 6). So at any instant after a word's last IN the machine has pulled exactly one transmit word more than it has
// pushed: I2STXLead = 1. For the 6 state-machine clocks (0.25 microseconds at the 24.6 MHz of 48 kHz) between the pull and the push the count is 2; a sample that lands there
// reads one word more, which is why an odd skew counts only once it persists (i2sSkewRun). The FIFO depth (4 words) is not in it: the old
// measure (DMA progress words, not FIFO pops) added the transmit FIFO level (3 or 4) and the receive FIFO level (0 or 1) and so read 5 or 6,
// the 5..5 and 5..6 seen on the board, with no real skew.
//
// If the board shows a constant other than this at rest (OffMin = OffMax = c), the DMA's in-flight word is counted differently from this
// derivation: c is then the in-step value and this constant is the one place to change. Only its parity matters for I2SSkewOdd.
const I2STXLead = 1

// I2SSkew is how many words the transmit stream is ahead of (positive) or behind the receive stream, given the measured offset (the port's
// OffMin or OffMax: words taken from the transmit FIFO minus words pushed into the receive FIFO). Zero when the directions are in step.
func I2SSkew(off int32) int32 { return off - I2STXLead }

// I2SSkewOdd reports an odd word skew: frames are L,R word pairs, so with an odd skew the transmit stream pairs the right word of one
// frame with the left word of the next, and the channels swap or mix.
func I2SSkewOdd(off int32) bool { return I2SSkew(off)&1 != 0 }

// i2sRecover is the late-core recovery: blocks are numbered by the DMA completion count, taken is the next to return and done-1 the newest
// finished one; it returns the block number to return next (done-1) and how many blocks were dropped. Whole blocks only, and a block is an
// even number of words, so the recovery cannot change the word parity of either stream; next&1 is the DMA channel of the newest block.
func i2sRecover(taken, done uint32) (next, dropped uint32) {
	if done-taken <= 1 {
		return taken, 0
	}
	return done - 1, done - 1 - taken
}

// i2sDropMissed is the recovery for a late audio core. Blocks are numbered by the DMA completion count: taken is the next one to
// return and done-1 the newest finished one. Every block before the newest is dropped as a pair: its receive words are not
// processed and its transmit twin (tx[j&1]) is cleared so the DMA does not replay what was written two blocks ago. It returns how many
// pairs were dropped (0 when the core is on time). The counters wrap like uint32.
func i2sDropMissed(tx *[2][I2SMaxBlockFrames * 2]uint32, words, taken, done uint32) (missed uint32) {
	if done-taken <= 1 {
		return 0
	}
	for j := taken; j != done-1; j++ {
		clear(tx[j&1][:words])
	}
	return done - 1 - taken
}
