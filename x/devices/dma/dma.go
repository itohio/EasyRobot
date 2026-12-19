// Package dma is the DMA controller of the RP2040 as a resource: 12 channels, and who has them. A device that moves data with DMA asks the
// allocator for its channels instead of naming numbers of its own, so that two devices cannot claim the same one and a channel's owner is
// the device that claimed it.
//
// A channel is a number the owner's registers are indexed by. This package holds no register: the allocator is pure bookkeeping, so it
// runs (and is tested) on a host, and a device on the audio path keeps its register access concrete and inlined. What the allocator
// promises is the numbers it hands out and their order, because a device that chains channels depends on them: a chain pair is channels 2k
// and 2k+1, ClaimPair hands back the lowest free pair, and the first pair claimed on a fresh chip is 0 and 1, the second 2 and 3.
//
// The allocator is not safe for concurrent use. Claim and release at start-up from one core, before the other core runs anything that
// uses a claimed channel; nothing on an audio path calls it.
package dma

import (
	"fmt"
	_ "unsafe" // TinyGo honours //go:section only in a package that imports unsafe

	"github.com/itohio/EasyRobot/x/devices"
)

// Channels is the number of DMA channels of the chip.
const Channels = 12

// Channel is a DMA channel number, 0 to Channels-1.
type Channel uint8

// Pair is a chain pair: channels A = 2k and B = 2k+1, each of which a device chains to the other (a ping-pong).
type Pair struct{ A, B Channel }

// Valid reports whether p is a chain pair of the chip.
func (p Pair) Valid() bool { return p.A.Valid() && p.A%2 == 0 && p.B == p.A+1 }

// Mask is the pair's two bits of the controller's per-channel words (Pending, Abort): bit n is channel n.
func (p Pair) Mask() uint32 { return 3 << p.A }

// None is no channel: what a failed claim returns.
const None Channel = 0xFF

// Num is the channel number as an int, for indexing the channel's registers.
func (c Channel) Num() int { return int(c) }

// Valid reports whether c is one of the chip's channels.
func (c Channel) Valid() bool { return c < Channels }

// Allocator keeps which channels are claimed. The zero value has all of them free.
type Allocator struct {
	claimed uint16 // bit n set: channel n is claimed
}

// Chip is the chip's allocator: the one every device on it claims from, because there is one DMA controller.
var Chip Allocator

// Claim returns the lowest free channel, for a device that needs one with no partner. It fails when all of them are claimed.
func (a *Allocator) Claim() (Channel, error) {
	for c := Channel(0); c < Channels; c++ {
		if a.claimed&(1<<c) == 0 {
			a.claimed |= 1 << c
			return c, nil
		}
	}
	return None, fmt.Errorf("dma: all %d channels are claimed: %w", Channels, devices.ErrInvalidState)
}

// ClaimPair returns a chain pair, channels 2k and 2k+1 for the lowest k at which both are free, for a device that chains a channel to its
// partner (a ping-pong). It fails when no such pair is left, even if two unpaired channels are.
func (a *Allocator) ClaimPair() (Pair, error) {
	for c := Channel(0); c+1 < Channels; c += 2 {
		if pair := uint16(3) << c; a.claimed&pair == 0 {
			a.claimed |= pair
			return Pair{c, c + 1}, nil
		}
	}
	return Pair{None, None}, fmt.Errorf("dma: no free chain pair of %d channels: %w", Channels, devices.ErrInvalidState)
}

// Release gives a claimed channel back. It fails for a channel that is not valid or not claimed (released twice, or never claimed): the
// owner's bookkeeping is wrong and nothing changes.
func (a *Allocator) Release(c Channel) error {
	if !c.Valid() || a.claimed&(1<<c) == 0 {
		return fmt.Errorf("dma: release of channel %d, which is not claimed: %w", c, devices.ErrInvalidState)
	}
	a.claimed &^= 1 << c
	return nil
}

// ReleasePair gives back both channels of a pair that ClaimPair returned. It fails, changing nothing, unless both are claimed.
func (a *Allocator) ReleasePair(p Pair) error {
	if !p.Valid() {
		return fmt.Errorf("dma: channels %d and %d are not a chain pair: %w", p.A, p.B, devices.ErrInvalidValue)
	}
	if a.claimed&uint16(p.Mask()) != uint16(p.Mask()) {
		return fmt.Errorf("dma: release of pair %d and %d, which is not claimed: %w", p.A, p.B, devices.ErrInvalidState)
	}
	a.claimed &^= uint16(p.Mask())
	return nil
}

// The channels TinyGo's own machine package drives (TinyGo 0.43, machine_rp2.go:115-116: spi0DMAChannel = iota, spi1DMAChannel; used at
// machine_rp2_spi.go:280,283, in the transmit-only path of SPI.Tx: a write with no read buffer, :80-81). Claim hands out the lowest free channel, which is 0, so a program that also
// uses those SPI transfers reserves them first: Chip.Reserve(TinyGoSPI0), Chip.Reserve(TinyGoSPI1). A program that does not use them
// reserves nothing, and Claim and ClaimPair behave as they always did.
const (
	TinyGoSPI0 Channel = 0 // machine.SPI0's transmit DMA
	TinyGoSPI1 Channel = 1 // machine.SPI1's transmit DMA
)

// Reserve takes a specific channel out of what Claim and ClaimPair hand out, for a channel that code outside this allocator drives (see
// TinyGoSPI0). A reservation is a claim: Claimed reports it and Release gives it back. It fails for a channel that is not valid
// (ErrInvalidValue) or is already claimed or reserved (ErrInvalidState), changing nothing.
func (a *Allocator) Reserve(c Channel) error {
	if !c.Valid() {
		return fmt.Errorf("dma: channel %d is not one of the chip's %d: %w", c, Channels, devices.ErrInvalidValue)
	}
	if a.claimed&(1<<c) != 0 {
		return fmt.Errorf("dma: channel %d is already claimed: %w", c, devices.ErrInvalidState)
	}
	a.claimed |= 1 << c
	return nil
}

// Claimed reports whether the channel is claimed.
func (a *Allocator) Claimed(c Channel) bool { return c.Valid() && a.claimed&(1<<c) != 0 }

// Free is the number of channels not claimed.
func (a *Allocator) Free() int {
	n := 0
	for c := Channel(0); c < Channels; c++ {
		if a.claimed&(1<<c) == 0 {
			n++
		}
	}
	return n
}

// Busy reports whether a channel is running, from its control word (Channel.Control; bit 24, BUSY). A channel must not be re-armed while it is.
// It is a function and not inlined, in RAM, as the port's was: the re-arm calls it for each channel it checks.
//
//go:section .ramfuncs
//go:noinline
func Busy(ctrl uint32) bool { return ctrl&(1<<24) != 0 }
