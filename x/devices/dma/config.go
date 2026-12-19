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
)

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
