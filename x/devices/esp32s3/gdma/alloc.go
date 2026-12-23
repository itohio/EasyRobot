// Package gdma is the ESP32-S3's GDMA controller as a resource: five channels and who has them, the descriptor chains the controller walks, and
// one RX channel's registers behind concrete methods. A device that moves data with GDMA (the camera's LCD_CAM, later an I2S RX or an SPI) is
// handed a channel by the program and drives it only through this package; no other package names a GDMA register (scripts/check-dma-owner.sh).
//
// It follows the RP2040 controller package x/devices/dma (CLAUDE.md rules 40-43): a pure allocator that runs on a host, a chip-wide Chip, and
// register access that is concrete, small, allocation-free methods. It is a separate package because that one fixes 12 channels, chain pairs
// and a control word the S3 does not have; the S3 works with link-list descriptors in SRAM, a peripheral select and burst bits.
//
// The allocator is not safe for concurrent use: claim at start-up, before anything runs that uses a claimed channel.
package gdma

import "github.com/itohio/EasyRobot/x/devices"

// Channels is the number of GDMA channels of the ESP32-S3. Each has an RX half and a TX half; the allocator hands out whole channels.
const Channels = 5

// Channel is a GDMA channel number, 0 to Channels-1.
type Channel uint8

// None is no channel: what a failed claim returns.
const None Channel = 0xFF

// Valid reports whether c is one of the chip's channels.
func (c Channel) Valid() bool { return c < Channels }

// TinyGoI2S is the channel TinyGo's machine.I2S takes for itself, for both directions: "GDMA channel 0 plays or fills" its ring (TinyGo 0.43.0
// machine/machine_esp32xx_i2s.go:15), and its register set is the channel-0 one (machine_esp32s3_i2s.go:31-41: OUT_CONF0_CH0, OUT_LINK_CH0,
// IN_CONF0_CH0, IN_LINK_CH0, IN_PERI_SEL_CH0 ...). It is fixed there, and machine.I2S exists in every build, so two users of channel 0 would
// corrupt each other without an error. Chip starts with it claimed: Claim never returns it, Release refuses it and Allocator.RX refuses it, all with devices.ErrInvalidValue (a value that is
// not the program's to use), where an unclaimed channel is devices.ErrInvalidState. The cost is that a
// program that never uses I2S cannot have channel 0 either.
const TinyGoI2S Channel = 0

// Allocator keeps which channels are claimed. The zero value has all of them free.
type Allocator struct {
	claimed uint8 // bit n set: channel n is claimed
}

// Chip is the chip's allocator, the one every device on it claims from, because there is one GDMA controller. Channel TinyGoI2S is claimed.
var Chip = Allocator{claimed: 1 << TinyGoI2S}

// Claim returns the lowest free channel. It fails (devices.ErrInvalidState) when all of them are claimed. The errors are the devices sentinels,
// unwrapped: fmt.Errorf would link fmt into every firmware that claims a channel (about 28 KB on the ESP32-S3).
func (a *Allocator) Claim() (Channel, error) {
	for c := Channel(0); c < Channels; c++ {
		if a.claimed&(1<<c) == 0 {
			a.claimed |= 1 << c
			return c, nil
		}
	}
	return None, devices.ErrInvalidState
}

// Release gives a claimed channel back. It fails, changing nothing, for a channel that is not valid or is TinyGoI2S (devices.ErrInvalidValue: channel 0
// is TinyGo's I2S's, claimed from the start and never given back) or not claimed (devices.ErrInvalidState: released twice, or never claimed).
func (a *Allocator) Release(c Channel) error {
	if !c.Valid() || c == TinyGoI2S {
		return devices.ErrInvalidValue
	}
	if a.claimed&(1<<c) == 0 {
		return devices.ErrInvalidState
	}
	a.claimed &^= 1 << c
	return nil
}

// checkRX is the allocator's part of Allocator.RX: a channel view is only for a channel this allocator has claimed. It fails for a channel that is
// not valid or is TinyGoI2S (devices.ErrInvalidValue: the channel belongs to TinyGo's I2S, whatever is claimed), and for a channel that is not claimed
// (devices.ErrInvalidState).
func (a *Allocator) checkRX(c Channel) error {
	if !c.Valid() || c == TinyGoI2S {
		return devices.ErrInvalidValue
	}
	if a.claimed&(1<<c) == 0 {
		return devices.ErrInvalidState
	}
	return nil
}

// Reserve takes a specific channel out of what Claim hands out, for a channel that code outside this package drives. A reservation is a claim:
// Claimed reports it and Release gives it back. It fails for a channel that is not valid (devices.ErrInvalidValue) or is already claimed
// (devices.ErrInvalidState), changing nothing.
func (a *Allocator) Reserve(c Channel) error {
	if !c.Valid() {
		return devices.ErrInvalidValue
	}
	if a.claimed&(1<<c) != 0 {
		return devices.ErrInvalidState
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
