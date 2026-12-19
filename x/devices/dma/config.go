package dma

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// The control word of a channel (CH0_CTRL_TRIG, RP2040 datasheet 2.5.7) is arithmetic and is built here, so that a host test can check
// every bit an option sets; the registers it is written to are in chan_rp2040.go, which asserts at build time that these positions are the
// ones the chip's register package names.

// Config is a channel's control word: enabled, the size of one transfer, chained to a channel, paced by a data request, with the address
// increments and the ring that the options set. NewConfig (rp2040 only) makes one with 32-bit transfers; WithSize and WithRing change
// those fields and nothing else.
type Config uint32

// Positions and widths of the control word's fields that the options set.
const (
	cfgSizePos  = 2 // DATA_SIZE, bits 3:2
	cfgSizeMask = 3 << cfgSizePos

	cfgRingSizePos  = 6 // RING_SIZE, bits 9:6
	cfgRingSizeMask = 0xF << cfgRingSizePos
	cfgRingSel      = 1 << 10 // RING_SEL
)

// MaxRingBits is the widest ring the RING_SIZE field holds: 2^15 bytes.
const MaxRingBits = 15

// Size is the width of one transfer: the unit TRANS_COUNT counts, and the step an incrementing address takes.
type Size uint8

// The sizes of the controller (DATA_SIZE 0, 1 and 2; 3 is reserved). A channel's addresses must be aligned to its size.
const (
	Size8  Size = 0 // a byte
	Size16 Size = 1 // a halfword
	Size32 Size = 2 // a word, the size NewConfig sets
)

// Bytes is the bytes one transfer of s moves: 1, 2 or 4.
func (s Size) Bytes() uint32 { return 1 << s }

// WithSize returns c with its transfer size set to s and every other bit as it was. It fails, returning c unchanged, for a value that is not
// one of Size8, Size16 and Size32: the controller's fourth encoding is reserved.
func (c Config) WithSize(s Size) (Config, error) {
	if s > Size32 {
		return c, fmt.Errorf("dma: transfer size %d is not 8, 16 or 32 bits: %w", s, devices.ErrInvalidValue)
	}
	return c&^cfgSizeMask | Config(s)<<cfgSizePos, nil
}

// Side is the address a ring wraps: the other one runs on as usual.
type Side uint8

// The two sides (RING_SEL 0 and 1).
const (
	RingRead  Side = 0 // the read address wraps
	RingWrite Side = 1 // the write address wraps
)

// RingBytes is the bytes of a ring of 2^bits: 0 for bits 0, which is no ring.
func RingBytes(bits uint) uint32 {
	if bits == 0 {
		return 0
	}
	return 1 << bits
}

// WithRing returns c with the address of side wrapping inside a region of 2^bits bytes (1 to MaxRingBits), and every other bit as it was; the
// region is aligned to its size, so the address the channel starts at must be too, and the count of the channel is unrelated to it: a ring
// is what a free-running capture paces with a data request. With bits 0 it turns the ring off, whichever side it was on. It fails,
// returning c unchanged, for more than MaxRingBits or for a side that is not RingRead or RingWrite.
func (c Config) WithRing(side Side, bits uint) (Config, error) {
	if bits > MaxRingBits || side > RingWrite {
		return c, fmt.Errorf("dma: a ring of 2^%d bytes on side %d does not fit (0 to %d bits, side 0 or 1): %w", bits, side, MaxRingBits, devices.ErrInvalidValue)
	}
	c &^= cfgRingSizeMask | cfgRingSel
	if bits == 0 {
		return c, nil
	}
	return c | Config(bits)<<cfgRingSizePos | Config(side)<<10, nil
}
