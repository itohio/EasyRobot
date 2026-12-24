//go:build rp2040

package pio

import (
	"device/rp"
	"fmt"
	"machine"
	"runtime/volatile"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
)

// The registers of PIO0. A device that holds a Claim configures, loads, starts and stops its own state machines and instruction range with
// these methods; it does not name the register block. Nothing here touches a state machine or an instruction slot outside the claim it
// is called on (the methods that take a state machine check it is in the claim), except Unreset, which is the block's own (the peripheral
// reset), and the audio core's accessors at the end, which read and clear flags of the one state machine they are given.

// PIO CTRL register fields (RP2040 data sheet 3.7, PIO0_CTRL), each four bits wide with one bit per state machine: the bit of state machine n is
// 1<<n inside the field.
const (
	ctrlSMEnable      = rp.PIO0_CTRL_SM_ENABLE_Pos      // SM_ENABLE, bits 3:0: the state machine runs (cleared: it stops, its state is kept)
	ctrlSMRestart     = rp.PIO0_CTRL_SM_RESTART_Pos     // SM_RESTART, bits 7:4: clears the state machine's internal state (shift counters, ISR, delay counter, a stalled instruction), not its FIFOs, OSR or x/y; self-clearing
	ctrlClkdivRestart = rp.PIO0_CTRL_CLKDIV_RESTART_Pos // CLKDIV_RESTART, bits 11:8: restarts the clock divider's phase, so dividers started together stay in phase; self-clearing
)

type smRegs struct {
	clkdiv, execctrl, shiftctrl, addr, instr, pinctrl volatile.Register32
}

func regs(sm SM) *smRegs {
	return (*smRegs)(unsafe.Add(unsafe.Pointer(&rp.PIO0.SM0_CLKDIV), uintptr(sm)*0x18))
}

// Unreset brings PIO0 out of reset (the peripheral reset): the block's own, done once before a claim is configured.
func Unreset() {
	const block = rp.RESETS_RESET_PIO0
	rp.RESETS.RESET.ClearBits(block)
	for !rp.RESETS.RESET_DONE.HasBits(block) {
	}
}

// Disable stops the claim's state machines (their state is kept) and no others.
func (c Claim) Disable() { rp.PIO0.CTRL.ClearBits(uint32(c.SMs) << ctrlSMEnable) }

// Load writes the program's instructions to the slots from offset on. The range must lie inside the claim's.
func (c Claim) Load(offset int, prog []uint16) error {
	if offset < int(c.Offset) || offset+len(prog) > int(c.Offset)+int(c.Len) {
		return fmt.Errorf("pio: %d instructions at slot %d are outside the claim (slots %d to %d): %w", len(prog), offset, c.Offset, int(c.Offset)+int(c.Len)-1, devices.ErrInvalidValue)
	}
	mem := (*[MemorySize]volatile.Register32)(unsafe.Pointer(&rp.PIO0.INSTR_MEM0))
	for i, w := range prog {
		mem[offset+i].Set(uint32(w))
	}
	return nil
}

// ConfigurePin gives the pin to PIO0 (its function select). The pin is the device's: the claim does not know which pins a program uses.
func (c Claim) ConfigurePin(pin uint8) {
	machine.Pin(pin).Configure(machine.PinConfig{Mode: machine.PinPIO0})
}

// SMConfig is a state machine's configuration: the clock divider (integer part; the fraction is 0), the wrap, the shift registers' auto
// push and pull (shift left, 32-bit threshold), and the pins: OUT, side-set and IN bases and the OUT and side-set counts.
type SMConfig struct {
	ClkDivInt           uint32
	WrapBottom, WrapTop uint32
	AutoPush, AutoPull  bool
	OutBase, OutCount   uint32
	SidesetBase         uint32
	SidesetCount        uint32
	InBase              uint32
}

// Configure writes the state machine's clock divider, execution control, shift control and pin control, in that order. The state machine
// must be in the claim and is not running.
func (c Claim) Configure(sm SM, cfg SMConfig) error {
	if !c.Has(sm) {
		return fmt.Errorf("pio: state machine %d is not in the claim: %w", sm, devices.ErrInvalidValue)
	}
	r := regs(sm)
	r.clkdiv.Set(cfg.ClkDivInt << rp.PIO0_SM0_CLKDIV_INT_Pos)
	r.execctrl.Set(cfg.WrapBottom<<rp.PIO0_SM0_EXECCTRL_WRAP_BOTTOM_Pos | cfg.WrapTop<<rp.PIO0_SM0_EXECCTRL_WRAP_TOP_Pos)
	var shift uint32
	if cfg.AutoPush {
		shift |= 1 << rp.PIO0_SM0_SHIFTCTRL_AUTOPUSH_Pos
	}
	if cfg.AutoPull {
		shift |= 1 << rp.PIO0_SM0_SHIFTCTRL_AUTOPULL_Pos
	}
	r.shiftctrl.Set(shift)
	r.pinctrl.Set(cfg.OutBase<<rp.PIO0_SM0_PINCTRL_OUT_BASE_Pos | cfg.SidesetBase<<rp.PIO0_SM0_PINCTRL_SIDESET_BASE_Pos |
		cfg.InBase<<rp.PIO0_SM0_PINCTRL_IN_BASE_Pos | cfg.OutCount<<rp.PIO0_SM0_PINCTRL_OUT_COUNT_Pos | cfg.SidesetCount<<rp.PIO0_SM0_PINCTRL_SIDESET_COUNT_Pos)
	return nil
}

// SetPindirs makes count pins from base outputs (out) or inputs by running a "set pindirs" instruction on the state machine, with the SET
// pins pointed at them for it; the pin control is restored.
func (c Claim) SetPindirs(sm SM, base, count uint32, out bool) error {
	if !c.Has(sm) {
		return fmt.Errorf("pio: state machine %d is not in the claim: %w", sm, devices.ErrInvalidValue)
	}
	r := regs(sm)
	saved := r.pinctrl.Get()
	r.pinctrl.Set(count<<rp.PIO0_SM0_PINCTRL_SET_COUNT_Pos | base<<rp.PIO0_SM0_PINCTRL_SET_BASE_Pos)
	var v uint16
	if out {
		v = 1<<count - 1
	}
	r.instr.Set(uint32(setPindirsInstr(v)))
	r.pinctrl.Set(saved)
	return nil
}

// ClearFIFOs empties the state machine's FIFOs, by joining and un-joining them (the join drops their contents).
func (c Claim) ClearFIFOs(sm SM) error {
	if !c.Has(sm) {
		return fmt.Errorf("pio: state machine %d is not in the claim: %w", sm, devices.ErrInvalidValue)
	}
	const fjoinRX = 1 << rp.PIO0_SM0_SHIFTCTRL_FJOIN_RX_Pos
	r := regs(sm)
	r.shiftctrl.SetBits(fjoinRX)
	r.shiftctrl.ClearBits(fjoinRX)
	return nil
}

// Restart clears the state machine's internal state (not its FIFOs, OSR or x/y).
func (c Claim) Restart(sm SM) error {
	if !c.Has(sm) {
		return fmt.Errorf("pio: state machine %d is not in the claim: %w", sm, devices.ErrInvalidValue)
	}
	rp.PIO0.CTRL.SetBits(uint32(1) << sm << ctrlSMRestart)
	return nil
}

// Exec runs one instruction on the stopped state machine, immediately.
func (c Claim) Exec(sm SM, ins uint16) error {
	if !c.Has(sm) {
		return fmt.Errorf("pio: state machine %d is not in the claim: %w", sm, devices.ErrInvalidValue)
	}
	regs(sm).instr.Set(uint32(ins))
	return nil
}

// Start enables the state machines in mask (all in the claim) and restarts their clock dividers, in one write, so that their clocks start in phase.
func (c Claim) Start(mask uint8) error {
	if mask&^c.SMs != 0 {
		return fmt.Errorf("pio: state machines %#b are not all in the claim %#b: %w", mask, c.SMs, devices.ErrInvalidValue)
	}
	rp.PIO0.CTRL.SetBits(uint32(mask)<<ctrlSMEnable | uint32(mask)<<ctrlClkdivRestart)
	return nil
}

// TXFIFO is the address of the state machine's transmit FIFO and RXFIFO that of its receive FIFO: the DMA's write and read addresses.
func TXFIFO(sm SM) uint32 { return uint32(uintptr(unsafe.Pointer(&rp.PIO0.TXF0)) + uintptr(sm)*4) }

// RXFIFO returns the address of state machine sm's receive FIFO (see TXFIFO).
func RXFIFO(sm SM) uint32 { return uint32(uintptr(unsafe.Pointer(&rp.PIO0.RXF0)) + uintptr(sm)*4) }

// The audio core's reads, concrete and inlined into its RAM functions (they take the state machine as a constant there). They name no
// register to the caller.

// StallFlags is the sticky FIFO debug word: the transmit stall flags in bits 27:24 and the receive stall flags in bits 3:0, one per state
// machine (a state machine that waited for a transmit word that was not there, or for a receive slot that was not free).
//
//go:inline
func StallFlags() uint32 { return rp.PIO0.FDEBUG.Get() }

// ClearStallFlags clears the state machine's two stall flags (write 1 to clear).
//
//go:inline
func ClearStallFlags(sm SM) {
	rp.PIO0.FDEBUG.Set(1<<(rp.PIO0_FDEBUG_TXSTALL_Pos+uint32(sm)) | 1<<(rp.PIO0_FDEBUG_RXSTALL_Pos+uint32(sm)))
}

// FIFOLevels is the words in the state machine's transmit and receive FIFOs.
//
//go:inline
func FIFOLevels(sm SM) (tx, rx int32) {
	fl := rp.PIO0.FLEVEL.Get() // TX0 bits 3:0, RX0 bits 7:4, TX1 bits 11:8, ... eight bits a state machine
	return int32(fl & (rp.PIO0_FLEVEL_TX0_Msk << (8 * uint32(sm))) >> (rp.PIO0_FLEVEL_TX0_Pos + 8*uint32(sm))),
		int32(fl & (rp.PIO0_FLEVEL_RX0_Msk << (8 * uint32(sm))) >> (rp.PIO0_FLEVEL_RX0_Pos + 8*uint32(sm)))
}
