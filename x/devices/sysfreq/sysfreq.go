// Package sysfreq reads the RP2040's system clock frequency from the clock hardware. It only reads: it holds no function that writes a clock
// or PLL register, so a device that needs the frequency (the I2S port derives its divider from it) can import it and still change nothing.
// The package that sets the clock is x/devices/sysclock, which reads back through this one.
package sysfreq

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// Limits of the chip's clocks.
const (
	// CrystalHz is the board crystal the reference clock and the PLL are fed from.
	CrystalHz = 12_000_000
	// MaxHz is the fastest system clock: the clock TinyGo runs the chip at.
	MaxHz = 200_000_000
)

// Regs is the clock registers the frequency is decoded from, as the chip holds them.
type Regs struct {
	RefCtrl, RefDiv    uint32 // CLOCKS.CLK_REF_CTRL, CLK_REF_DIV
	SysCtrl, SysDiv    uint32 // CLOCKS.CLK_SYS_CTRL, CLK_SYS_DIV
	PLLCS, PLLFB, PLLP uint32 // PLL_SYS.CS, FBDIV_INT, PRIM
}

// Decode is the system clock in Hz the registers make, or an error when they hold a clock this package does not decode (a clock source with
// no known frequency, a divider other than 1, a PLL that has not locked): it never guesses. The chip's datasheet fields:
//   - CLK_REF_CTRL.SRC (bits 1:0) = 2 is the crystal; CLK_REF_DIV.INT (bits 9:8) = 1.
//   - CLK_SYS_CTRL.SRC (bit 0): 0 is clk_ref, 1 the auxiliary mux, whose AUXSRC (bits 7:5) = 0 is the system PLL; CLK_SYS_DIV is INT (bits
//     31:8) = 1 and FRAC (bits 7:0) = 0.
//   - PLL_SYS: CS.REFDIV (bits 5:0) divides the crystal, CS.LOCK (bit 31), FBDIV_INT (bits 11:0), PRIM.POSTDIV1 (bits 18:16) and POSTDIV2
//     (bits 14:12): VCO = crystal / REFDIV x FBDIV, output = VCO / POSTDIV1 / POSTDIV2.
func Decode(r Regs) (uint32, error) {
	if src := r.RefCtrl & 0x3; src != 2 {
		return 0, fmt.Errorf("sysfreq: clk_ref source %d is not the crystal: %w", src, devices.ErrInvalidState)
	}
	if div := (r.RefDiv >> 8) & 0x3; div != 1 {
		return 0, fmt.Errorf("sysfreq: clk_ref divider %d, not 1: %w", div, devices.ErrInvalidState)
	}
	if div, frac := r.SysDiv>>8, r.SysDiv&0xFF; div != 1 || frac != 0 {
		return 0, fmt.Errorf("sysfreq: clk_sys divider %d + %d/256, not 1: %w", div, frac, devices.ErrInvalidState)
	}
	if r.SysCtrl&0x1 == 0 {
		return CrystalHz, nil // clk_sys runs from clk_ref
	}
	if aux := (r.SysCtrl >> 5) & 0x7; aux != 0 {
		return 0, fmt.Errorf("sysfreq: clk_sys auxiliary source %d is not the system PLL: %w", aux, devices.ErrInvalidState)
	}
	if r.PLLCS&(1<<31) == 0 {
		return 0, fmt.Errorf("sysfreq: the system PLL is not locked: %w", devices.ErrInvalidState)
	}
	ref, fb, p1, p2 := r.PLLCS&0x3F, r.PLLFB&0xFFF, (r.PLLP>>16)&0x7, (r.PLLP>>12)&0x7
	if ref == 0 || fb == 0 || p1 == 0 || p2 == 0 {
		return 0, fmt.Errorf("sysfreq: the system PLL has reference divider %d, feedback %d, post dividers %d and %d: %w", ref, fb, p1, p2, devices.ErrInvalidState)
	}
	return uint32(uint64(CrystalHz) * uint64(fb) / uint64(ref) / uint64(p1) / uint64(p2)), nil
}
