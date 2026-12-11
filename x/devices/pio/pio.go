// Package pio is the RP2040's PIO block as a resource: its four state machines and its 32 instruction slots, and who has them. A device that
// runs a PIO program claims the state machines and the instruction range it needs, and touches only those: the claim is the program's
// (no other device's state machine is stopped, no other device's instructions overwritten) and the device does not name the registers.
//
// The allocator is bookkeeping and runs on a host. The registers are in pio_rp2040.go, behind methods of the claim: the state machines'
// configuration, the instruction load, start and stop, and the FIFO and stall words the audio core reads. The source check
// scripts/check-dma-owner.sh fails any other package that names rp.PIO*.
//
// The programs of the I2S port use absolute jump addresses, so a claim is the lowest free range and a program that is not relocatable
// checks that it got the offset it was written for. The allocator is not safe for concurrent use: claim at start-up from one core.
package pio

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

const (
	// StateMachines is the number of state machines of a PIO block.
	StateMachines = 4
	// MemorySize is the number of instruction slots of a PIO block.
	MemorySize = 32
)

// SM is a state machine number, 0 to StateMachines-1.
type SM uint8

// Claim is what a device holds of a PIO block: some state machines (a mask, bit n is state machine n) and a range of instruction slots.
type Claim struct {
	SMs    uint8 // the state machines, bit n for state machine n
	Offset uint8 // the first instruction slot
	Len    uint8 // the slots, Offset to Offset+Len-1
}

// Valid reports whether the claim names at least one state machine and a range inside the block.
func (c Claim) Valid() bool {
	return c.SMs != 0 && c.SMs < 1<<StateMachines && int(c.Offset)+int(c.Len) <= MemorySize
}

// Has reports whether state machine sm is in the claim.
func (c Claim) Has(sm SM) bool { return sm < StateMachines && c.SMs&(1<<sm) != 0 }

// SM is the i-th state machine of the claim, lowest first (0 is the first), or false when the claim has fewer.
func (c Claim) SM(i int) (SM, bool) {
	for sm := SM(0); sm < StateMachines; sm++ {
		if c.SMs&(1<<sm) != 0 {
			if i == 0 {
				return sm, true
			}
			i--
		}
	}
	return 0, false
}

// Block keeps which state machines and instruction slots of one PIO block are claimed. The zero value has all of them free.
type Block struct {
	sms uint8  // bit n set: state machine n is claimed
	mem uint32 // bit n set: instruction slot n is claimed
}

// PIO0 is the block the I2S port runs on, the one every device on it claims from.
var PIO0 Block

// Claim takes the lowest free sms state machines and the lowest free run of memLen consecutive instruction slots, for a device's program.
// It fails, claiming nothing, when the block has not that many of either.
func (b *Block) Claim(sms, memLen int) (Claim, error) {
	if sms < 1 || sms > StateMachines || memLen < 1 || memLen > MemorySize {
		return Claim{}, fmt.Errorf("pio: claim of %d state machines and %d instruction slots: %w", sms, memLen, devices.ErrInvalidValue)
	}
	var mask uint8
	for sm := SM(0); sm < StateMachines && popcount(uint32(mask)) < sms; sm++ {
		if b.sms&(1<<sm) == 0 {
			mask |= 1 << sm
		}
	}
	if popcount(uint32(mask)) < sms {
		return Claim{}, fmt.Errorf("pio: %d state machines free, %d asked: %w", StateMachines-popcount(uint32(b.sms)), sms, devices.ErrInvalidState)
	}
	run := uint32(1)<<memLen - 1
	for off := 0; off+memLen <= MemorySize; off++ {
		if b.mem&(run<<off) == 0 {
			b.sms |= mask
			b.mem |= run << off
			return Claim{SMs: mask, Offset: uint8(off), Len: uint8(memLen)}, nil
		}
	}
	return Claim{}, fmt.Errorf("pio: no free run of %d instruction slots: %w", memLen, devices.ErrInvalidState)
}

// Release gives a claim back. It fails, changing nothing, unless every state machine and slot of it is claimed.
func (b *Block) Release(c Claim) error {
	if !c.Valid() {
		return fmt.Errorf("pio: release of an invalid claim %+v: %w", c, devices.ErrInvalidValue)
	}
	run := (uint32(1)<<c.Len - 1) << c.Offset
	if b.sms&c.SMs != c.SMs || b.mem&run != run {
		return fmt.Errorf("pio: release of %+v, which is not claimed: %w", c, devices.ErrInvalidState)
	}
	b.sms &^= c.SMs
	b.mem &^= run
	return nil
}

func popcount(v uint32) int {
	n := 0
	for ; v != 0; v &= v - 1 {
		n++
	}
	return n
}

// setPindirsInstr is the instruction "set pindirs, v": it makes the SET pins inputs (0) or outputs (1), v being the low five bits.
func setPindirsInstr(v uint16) uint16 { return 0xE080 | v&0x1F }
