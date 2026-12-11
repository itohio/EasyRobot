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

	"github.com/itohio/EasyRobot/x/devices"
)

// Channels is the number of DMA channels of the chip.
const Channels = 12

// Channel is a DMA channel number, 0 to Channels-1.
type Channel uint8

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
func (a *Allocator) ClaimPair() (first, second Channel, err error) {
	for c := Channel(0); c+1 < Channels; c += 2 {
		if pair := uint16(3) << c; a.claimed&pair == 0 {
			a.claimed |= pair
			return c, c + 1, nil
		}
	}
	return None, None, fmt.Errorf("dma: no free chain pair of %d channels: %w", Channels, devices.ErrInvalidState)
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
func (a *Allocator) ReleasePair(first, second Channel) error {
	if !first.Valid() || first%2 != 0 || second != first+1 {
		return fmt.Errorf("dma: channels %d and %d are not a chain pair: %w", first, second, devices.ErrInvalidValue)
	}
	if pair := uint16(3) << first; a.claimed&pair != pair {
		return fmt.Errorf("dma: release of pair %d and %d, which is not claimed: %w", first, second, devices.ErrInvalidState)
	}
	a.claimed &^= uint16(3) << first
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
