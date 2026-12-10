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
