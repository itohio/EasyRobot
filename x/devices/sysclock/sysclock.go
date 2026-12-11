// Package sysclock owns the chip's system clock: the plans it can run at, Set to move it, and the correction TinyGo's peripherals need after
// it moves. Nothing else in x/devices changes the system clock: a device that needs a rate derived from it (the I2S port's divider, an I2C
// bit rate) reads the frequency from x/devices/sysfreq, which only reads, and either derives from it or refuses.
package sysclock

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/sysfreq"
)

// PLL is a setting of the RP2040's system PLL: the 12 MHz crystal (reference divider 1) times FB (VCO), divided by Post1 then Post2.
type PLL struct {
	FB, Post1, Post2 uint32
}

// Limits of the RP2040's PLL (the crystal and the fastest system clock are x/devices/sysfreq's).
const (
	pllVCOMin = 750_000_000
	pllVCOMax = 1_600_000_000
)

// VCOHz is the oscillator frequency.
func (p PLL) VCOHz() uint32 { return sysfreq.CrystalHz * p.FB }

// Hz is the system clock the PLL makes.
func (p PLL) Hz() uint32 { return p.VCOHz() / (p.Post1 * p.Post2) }

// regs is what the PLL's registers hold for this setting: CS (the reference divider 1), FBDIV_INT and PRIM (POSTDIV1 in bits 18:16, POSTDIV2
// in bits 14:12). Set writes them; sysfreq reads them back.
func (p PLL) regs() (cs, fb, prim uint32) { return 1, p.FB, p.Post1<<16 | p.Post2<<12 }

func (p PLL) validate() error {
	if p.FB < 16 || p.FB > 320 || p.Post1 < 1 || p.Post1 > 7 || p.Post2 < 1 || p.Post2 > p.Post1 {
		return fmt.Errorf("sysclock: PLL %+v is outside the chip's divider ranges: %w", p, devices.ErrInvalidValue)
	}
	if v := p.VCOHz(); v < pllVCOMin || v > pllVCOMax {
		return fmt.Errorf("sysclock: PLL %+v: VCO %d Hz is outside %d to %d: %w", p, v, pllVCOMin, pllVCOMax, devices.ErrInvalidValue)
	}
	return nil
}

// Plan is a system clock: the frequency, and the PLL setting that makes it, or none (the zero PLL) for the clock TinyGo started the chip with.
type Plan struct {
	// PLL is the system PLL setting that makes Hz. The zero value means none: the system clock stays what TinyGo started with.
	PLL PLL
	// Hz is the system clock the plan runs at.
	Hz uint32
}

// The plans. MHz200 is TinyGo's own clock and changes nothing; the others re-program the system PLL.
var (
	// MHz200 is TinyGo's clock, 200 MHz, no PLL change.
	MHz200 = Plan{Hz: 200_000_000}
	// MHz196_5 is 12 x 131 / (4 x 2).
	MHz196_5 = Plan{PLL: PLL{FB: 131, Post1: 4, Post2: 2}, Hz: 196_500_000}
	// MHz196_8 is 12 x 82 / (5 x 1): the owner's clock for the I2S port (divider 8, 48,046.875 Hz).
	MHz196_8 = Plan{PLL: PLL{FB: 82, Post1: 5, Post2: 1}, Hz: 196_800_000}
	// MHz172 is 12 x 86 / (6 x 1).
	MHz172 = Plan{PLL: PLL{FB: 86, Post1: 6, Post2: 1}, Hz: 172_000_000}
	// MHz61_44 is 12 x 128 / (5 x 5): the one system clock that makes exactly 48 kHz with MCLK = 256 fs (an I2S bit clock of 20 cycles).
	MHz61_44 = Plan{PLL: PLL{FB: 128, Post1: 5, Post2: 5}, Hz: 61_440_000}
)

// HasPLL reports whether the plan re-programs the system PLL.
func (p Plan) HasPLL() bool { return p.PLL.FB != 0 }

// Validate checks the arithmetic of a plan, on any platform: a frequency up to sysfreq.MaxHz and, when there is a PLL, one inside the chip's limits
// that makes Hz.
func (p Plan) Validate() error {
	if p.Hz == 0 || p.Hz > sysfreq.MaxHz {
		return fmt.Errorf("sysclock: system clock %d Hz: %w", p.Hz, devices.ErrInvalidValue)
	}
	if p.HasPLL() {
		if err := p.PLL.validate(); err != nil {
			return err
		}
		if p.PLL.Hz() != p.Hz {
			return fmt.Errorf("sysclock: PLL %+v makes %d Hz, the plan says %d Hz: %w", p.PLL, p.PLL.Hz(), p.Hz, devices.ErrInvalidValue)
		}
	}
	return nil
}

// TinyGoFreq corrects a frequency for TinyGo's peripherals when the plan moves the system clock. TinyGo derives the dividers of UART (baud
// rate), I2C, SPI (bit rate) from machine.CPUFrequency(), a compile-time constant (tinygoHz, 200 MHz for the RP2040) that no PLL change
// updates, so after a plan with a PLL at Hz the peripheral runs at want x Hz / tinygoHz (1.6 % slow at 196.8 MHz: a 400 kHz I2C is
// 393.6 kHz). The frequency to hand to Configure for it to run at want is want x tinygoHz / Hz. With no PLL (MHz200, the clock TinyGo set)
// it is want. This is the one place the correction is made; machine.CPUFrequency() is not changed and no toolchain is patched.
func (p Plan) TinyGoFreq(want, tinygoHz uint32) uint32 {
	return uint32((uint64(want)*uint64(tinygoHz) + uint64(p.Hz)/2) / uint64(p.Hz))
}

// TinyGoPeriod is the same for TinyGo's PWM, which takes a period in nanoseconds and derives the counter from machine.CPUFrequency(): the
// period to hand it for the output to last want nanoseconds is want x Hz / tinygoHz.
func (p Plan) TinyGoPeriod(want uint64, tinygoHz uint32) uint64 {
	return (want*uint64(p.Hz) + uint64(tinygoHz)/2) / uint64(tinygoHz)
}
