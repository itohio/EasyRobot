package i2s

// Slot words carry a 24-bit two's-complement sample in their top 24 bits.
// The low byte is ignored on receive and zero on transmit.

const (
	sampleMax = 1<<(SampleBits-1) - 1
	sampleMin = -1 << (SampleBits - 1)
	slotShift = SlotBits - SampleBits
)

// Unpack converts slot words to sign-extended 24-bit samples and returns
// the number converted, the shorter of the two slices.
func Unpack(dst []int32, src []uint32) int {
	n := min(len(dst), len(src))
	for i := range n {
		dst[i] = int32(src[i]) >> slotShift
	}
	return n
}

// Pack converts samples to slot words, saturating to 24 bits, and returns
// the number converted, the shorter of the two slices.
func Pack(dst []uint32, src []int32) int {
	n := min(len(dst), len(src))
	for i := range n {
		dst[i] = uint32(clamp(src[i])) << slotShift
	}
	return n
}

// Split unpacks interleaved frames (left word, right word, ...) into two
// channel slices and returns the number of frames converted.
func Split(left, right []int32, frames []uint32) int {
	n := min(len(left), len(right), len(frames)/2)
	for i := range n {
		left[i] = int32(frames[2*i]) >> slotShift
		right[i] = int32(frames[2*i+1]) >> slotShift
	}
	return n
}

// Join packs two channel slices into interleaved frames, saturating to 24
// bits, and returns the number of frames converted.
func Join(frames []uint32, left, right []int32) int {
	n := min(len(left), len(right), len(frames)/2)
	for i := range n {
		frames[2*i] = uint32(clamp(left[i])) << slotShift
		frames[2*i+1] = uint32(clamp(right[i])) << slotShift
	}
	return n
}

func clamp(v int32) int32 {
	if v > sampleMax {
		return sampleMax
	}
	if v < sampleMin {
		return sampleMin
	}
	return v
}

// i2sBusy reports whether a DMA channel is still running, from its control word (bit 24 BUSY). A channel must never be re-armed while
// it is: writing its read/write address and count restarts the block at an arbitrary word (an odd one swaps the channels). The service
// leaves a busy channel alone and counts the fault. In RAM because the flash-write loop uses it.
//
//go:section .ramfuncs
//go:noinline
func i2sBusy(ctrl uint32) bool { return ctrl&(1<<24) != 0 }

// i2sPassBlock is the pass-through the audio core's RAM loop runs while the flash is written: one received block becomes the transmit
// block, frame for frame, so left stays left. The low byte is cleared. gain is the output gain, Q15: unity copies exactly, lower scales
// the sample at 16-bit resolution. It is for the RAM loop: no calls, no bounds-check failure paths.
//
//go:section .ramfuncs
//go:noinline
func i2sPassBlock(rx, tx *[MaxBlockFrames * 2]uint32, words uint32, gain int32) {
	if rx == nil || tx == nil { // explicit, so the compiler adds no nil-check panic call (a call into flash)
		return
	}
	n := int(words) &^ 1                                   // whole frames
	for i := 0; i < n && i < len(rx) && i < len(tx); i++ { // the length tests leave no bounds-check panic call either
		w := rx[i] &^ 0xFF
		if gain != 1<<15 {
			w = uint32(int32(w)>>16*gain>>15) << 16 // 16-bit resolution: the product must fit 32 bits
		}
		tx[i] = w
	}
}

// firstLowByteWord finds the first word of a received block whose low byte is not zero. A 24-bit sample sits in the top 24 bits of a 32-bit
// slot and the 8 bits under it are zero on the wire, so a word with bits there was not read as it was sent: a bit slip, or a line disturbed
// while it was sampled. The port counts such blocks (Stats.RXBad) and keeps the first word, so the next report says which kind it was.
//
//go:section .ramfuncs
//go:noinline
func firstLowByteWord(rx []uint32) (index int, word uint32, found bool) {
	for i := uint(0); i < uint(len(rx)); i++ { // unsigned and not range: the bounds test is then the loop test, and no panic call (a call into flash) is left
		if w := rx[i]; w&0xFF != 0 {
			return int(i), w, true
		}
	}
	return 0, 0, false
}

// fifoStalls decodes the PIO's sticky FIFO debug flags for one state machine: tx is set when it stalled on an empty transmit FIFO (the DMA
// did not keep it filled: an underrun, the DAC was fed late), rx when it stalled on a full receive FIFO (the DMA did not empty it: an
// overrun). FDEBUG has the transmit stall flags in bits 27:24 and the receive stall flags in bits 3:0, one bit per machine.
func fifoStalls(fdebug, sm uint32) (tx, rx bool) {
	return fdebug>>(24+sm)&1 != 0, fdebug>>sm&1 != 0
}
