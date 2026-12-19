//go:build rp2040

package dma

import (
	"device/rp"
	"runtime/volatile"
	"unsafe"
)

// The registers of the controller. A device that claimed a channel moves data with these methods and nothing else: the register block is not
// exported, and the source check scripts/check-dma-owner.sh fails the build of any other package that names it.
//
// They are what an audio core calls on every block, so they are concrete (methods on Channel, no interface), small, integer only, and
// inlined (//go:inline) into the caller, which is the audio core's RAM function: the code is then the volatile access at a constant offset
// from the controller's base that the audio path had before the controller was a device. They are deliberately not //go:section
// .ramfuncs themselves: an inlined body takes the section of its caller, and one that the compiler did not inline is a call into flash,
// which scripts/check-ramfuncs.sh fails.

const (
	base = 0x50000000 // DMA

	chanStride = 0x40 // channel n's registers start at base + n*0x40
	offRead    = 0x00 // READ_ADDR
	offWrite   = 0x04 // WRITE_ADDR
	offCount   = 0x08 // TRANS_COUNT
	offTrig    = 0x0C // CTRL_TRIG: writing it starts the channel
	offAL1     = 0x10 // AL1_CTRL: the same control word as CTRL_TRIG, writing it does not start the channel
	offINTR    = 0x400
)

// TREQ is a data request (the pacing signal of a channel).
const (
	TREQPIO0TX0 = 0 // PIO0's TX FIFO of state machine 0
	TREQPIO0RX0 = 4 // PIO0's RX FIFO of state machine 0
)

// The positions config.go builds the control word with are the chip's: a build with a different register layout stops here.
const (
	_ = uint(rp.DMA_CH0_CTRL_TRIG_DATA_SIZE_Msk - cfgSizeMask)
	_ = uint(cfgSizeMask - rp.DMA_CH0_CTRL_TRIG_DATA_SIZE_Msk)
	_ = uint(rp.DMA_CH0_CTRL_TRIG_DATA_SIZE_Pos - cfgSizePos)
	_ = uint(cfgSizePos - rp.DMA_CH0_CTRL_TRIG_DATA_SIZE_Pos)
	_ = uint(rp.DMA_CH0_CTRL_TRIG_RING_SIZE_Msk - cfgRingSizeMask)
	_ = uint(cfgRingSizeMask - rp.DMA_CH0_CTRL_TRIG_RING_SIZE_Msk)
	_ = uint(rp.DMA_CH0_CTRL_TRIG_RING_SIZE_Pos - cfgRingSizePos)
	_ = uint(cfgRingSizePos - rp.DMA_CH0_CTRL_TRIG_RING_SIZE_Pos)
	_ = uint(rp.DMA_CH0_CTRL_TRIG_RING_SEL - cfgRingSel)
	_ = uint(cfgRingSel - rp.DMA_CH0_CTRL_TRIG_RING_SEL)
)

// NewConfig makes the control word of a channel that moves 32-bit words, is paced by treq (TREQPIO0TX0 ...), chains to chain when its count
// runs out, and increments its read address (incrRead) or write address (incrWrite).
func NewConfig(treq uint32, chain Channel, incrRead, incrWrite bool) Config {
	v := uint32(rp.DMA_CH0_CTRL_TRIG_EN) | 2<<rp.DMA_CH0_CTRL_TRIG_DATA_SIZE_Pos |
		uint32(chain)<<rp.DMA_CH0_CTRL_TRIG_CHAIN_TO_Pos | treq<<rp.DMA_CH0_CTRL_TRIG_TREQ_SEL_Pos
	if incrRead {
		v |= rp.DMA_CH0_CTRL_TRIG_INCR_READ_Msk
	}
	if incrWrite {
		v |= rp.DMA_CH0_CTRL_TRIG_INCR_WRITE_Msk
	}
	return Config(v)
}

func reg(c Channel, off uintptr) *uint32 {
	return (*uint32)(unsafe.Pointer(uintptr(base) + uintptr(c)*chanStride + off))
}

// Setup loads the channel's addresses, count and control word without starting it: a channel chained to from another starts when that
// one finishes.
func (c Channel) Setup(read, write, count uint32, cfg Config) {
	volatile.StoreUint32(reg(c, offRead), read)
	volatile.StoreUint32(reg(c, offWrite), write)
	volatile.StoreUint32(reg(c, offCount), count)
	volatile.StoreUint32(reg(c, offAL1), uint32(cfg))
}

// Trigger writes the control word that starts the channel.
func (c Channel) Trigger(cfg Config) { volatile.StoreUint32(reg(c, offTrig), uint32(cfg)) }

// SetRead is the re-arm of a transmit channel: the next block's read address (the count is SetCount's).
//
//go:inline
func (c Channel) SetRead(addr uint32) { volatile.StoreUint32(reg(c, offRead), addr) }

// SetWrite is the re-arm of a receive channel: the next block's write address.
//
//go:inline
func (c Channel) SetWrite(addr uint32) { volatile.StoreUint32(reg(c, offWrite), addr) }

// SetCount sets the words the channel moves before it finishes.
//
//go:inline
func (c Channel) SetCount(n uint32) { volatile.StoreUint32(reg(c, offCount), n) }

// Count is the words the channel has left to move.
//
//go:inline
func (c Channel) Count() uint32 { return volatile.LoadUint32(reg(c, offCount)) }

// Control is the channel's control word, with its status bits (BUSY among them: see Busy).
//
//go:inline
func (c Channel) Control() uint32 { return volatile.LoadUint32(reg(c, offAL1)) }

// Pending is the raw completion bits, one per channel (bit n is channel n): set when a channel finished a block, until ClearPending.
//
//go:inline
func Pending() uint32 { return volatile.LoadUint32((*uint32)(unsafe.Pointer(uintptr(base + offINTR)))) }

// ClearPending clears the completion bits that are set in mask (write 1 to clear).
//
//go:inline
func ClearPending(mask uint32) {
	volatile.StoreUint32((*uint32)(unsafe.Pointer(uintptr(base+offINTR))), mask)
}

// Abort stops the channels in mask (bit n is channel n) and returns when they have stopped.
func Abort(mask uint32) {
	rp.DMA.CHAN_ABORT.Set(mask)
	for rp.DMA.CHAN_ABORT.Get() != 0 {
	}
}

// Unreset brings the controller out of reset (the peripheral reset): the device's own, done once before a channel is set up.
func Unreset() {
	const block = rp.RESETS_RESET_DMA
	rp.RESETS.RESET.ClearBits(block)
	for !rp.RESETS.RESET_DONE.HasBits(block) {
	}
}
