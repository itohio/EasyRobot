package i2s

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// Clock is the one configuration point of the port's rates: the system clock (the PLL settings that make it, or none), the integer divider
// of it that feeds every state machine (they start together), and how many state machine cycles one master clock period and one bit clock
// period take. Everything else is derived: a frame is 64 bit clock periods, MCLK is 256 fs and BCK 64 fs exactly, whatever the row.
//
// The sample rate is not asked for: it is what the clock makes (FSHz). Whatever depends on it (a filter cutoff, a tone, a time in seconds)
// is designed from the port's SampleRate.
type Clock struct {
	// PLL is the system PLL setting that makes SysHz. The zero value means none: the system clock stays what TinyGo started with.
	PLL PLL
	// SysHz is the system clock the plan runs at.
	SysHz uint32
	// Div is the integer divider of SysHz for every state machine, 1 to 65535.
	Div uint32
	// MCLKCycles is the state machine cycles in one master clock period, at least 2 (one high, one low).
	MCLKCycles uint32
	// BCKCycles is the state machine cycles in one bit clock period: 4 x MCLKCycles, so that MCLK is 256 fs.
	BCKCycles uint32
}

// bitsPerFrame is the bit clock periods in a frame: two 32-bit slots.
const bitsPerFrame = 64

// HasPLL reports whether the plan re-programs the system PLL.
func (c Clock) HasPLL() bool { return c.PLL.FB != 0 }

func (c Clock) cyclesPerFrame() uint64 { return bitsPerFrame * uint64(c.BCKCycles) }

// CyclesPerBlock is the system clock cycles one block of frames frames takes: the budget of the core that serves the port (a core cycle is a
// system clock cycle; this is not machine.CPUFrequency() / fs, which assumes TinyGo's 200 MHz after the PLL has been changed).
func (c Clock) CyclesPerBlock(frames int) uint32 {
	return uint32(uint64(c.Div) * c.cyclesPerFrame() * uint64(frames))
}

// FSMilliHz is the frame rate (LRCK) in millihertz: SysHz / (Div x cycles in a frame).
func (c Clock) FSMilliHz() uint64 {
	return uint64(c.SysHz) * 1000 / (uint64(c.Div) * c.cyclesPerFrame())
}

// BCKMilliHz is the bit clock in millihertz.
func (c Clock) BCKMilliHz() uint64 {
	return uint64(c.SysHz) * 1000 / (uint64(c.Div) * uint64(c.BCKCycles))
}

// MCLKMilliHz is the master clock in millihertz.
func (c Clock) MCLKMilliHz() uint64 {
	return uint64(c.SysHz) * 1000 / (uint64(c.Div) * uint64(c.MCLKCycles))
}

// FSHz is the frame rate in Hz, exactly as the divider makes it (48,828.125 for 200 MHz and divider 8): what a filter or a tone is designed
// from. FS is the same rounded to whole Hz, for a banner.
func (c Clock) FSHz() float64 {
	return float64(c.SysHz) / (float64(c.Div) * float64(c.cyclesPerFrame()))
}

// FS is the frame rate in Hz, rounded.
func (c Clock) FS() uint32 { return uint32((c.FSMilliHz() + 500) / 1000) }

// String says the plan the way a boot banner should: the system clock, the divider and the rates.
func (c Clock) String() string {
	return fmt.Sprintf("sys %d Hz / %d = state machine clock %d Hz; fs %d.%03d Hz, BCK %d Hz, MCLK %d Hz",
		c.SysHz, c.Div, c.SysHz/c.Div, c.FSMilliHz()/1000, c.FSMilliHz()%1000, (c.BCKMilliHz()+500)/1000, (c.MCLKMilliHz()+500)/1000)
}

// TinyGoFreq corrects a frequency for TinyGo's peripherals when the plan moves the system clock. TinyGo derives the dividers of UART (baud
// rate), I2C, SPI (bit rate) from machine.CPUFrequency(), a compile-time constant (tinygoHz, 200 MHz for the RP2040) that no PLL change
// updates, so after a plan with a PLL at SysHz the peripheral runs at want x SysHz / tinygoHz (1.6 % slow at 196.8 MHz: a 400 kHz I2C is
// 393.6 kHz). The frequency to hand to Configure for it to run at want is want x tinygoHz / SysHz. With no PLL (RowB, the clock TinyGo set) it
// is want. This is the one place the correction is made; machine.CPUFrequency() is not changed and no toolchain is patched.
func (c Clock) TinyGoFreq(want, tinygoHz uint32) uint32 {
	return uint32((uint64(want)*uint64(tinygoHz) + uint64(c.SysHz)/2) / uint64(c.SysHz))
}

// TinyGoPeriod is the same for TinyGo's PWM, which takes a period in nanoseconds and derives the counter from machine.CPUFrequency(): the
// period to hand it for the output to last want nanoseconds is want x SysHz / tinygoHz.
func (c Clock) TinyGoPeriod(want uint64, tinygoHz uint32) uint64 {
	return (want*uint64(c.SysHz) + uint64(tinygoHz)/2) / uint64(tinygoHz)
}

// Validate checks the arithmetic of a plan, on any platform: an integer divider in range, whole cycle counts that make MCLK 256 fs and BCK
// 64 fs, and a PLL (when there is one) inside the chip's limits that makes SysHz.
func (c Clock) Validate() error {
	if c.Div < 1 || c.Div > 0xFFFF {
		return fmt.Errorf("i2s: divider %d: %w", c.Div, devices.ErrInvalidValue)
	}
	if c.MCLKCycles < 2 {
		return fmt.Errorf("i2s: %d state machine cycles per master clock period, at least 2 (one high, one low): %w", c.MCLKCycles, devices.ErrInvalidValue)
	}
	if c.BCKCycles != 4*c.MCLKCycles {
		return fmt.Errorf("i2s: %d cycles per bit clock period and %d per master clock period: MCLK is not 256 fs: %w", c.BCKCycles, c.MCLKCycles, devices.ErrInvalidValue)
	}
	if c.SysHz == 0 || c.SysHz > MaxSysHz {
		return fmt.Errorf("i2s: system clock %d Hz: %w", c.SysHz, devices.ErrInvalidValue)
	}
	if c.HasPLL() {
		if err := c.PLL.validate(); err != nil {
			return err
		}
		if c.PLL.SysHz() != c.SysHz {
			return fmt.Errorf("i2s: PLL %+v makes %d Hz, the plan says %d Hz: %w", c.PLL, c.PLL.SysHz(), c.SysHz, devices.ErrInvalidValue)
		}
	}
	return nil
}

// Supported reports whether the port's state machine programs run this plan: they take 8 cycles per bit clock period and 2 per master clock
// period (rows B to E). A plan that Validate accepts and Supported refuses needs other programs (row F).
func (c Clock) Supported() error {
	if c.BCKCycles != 8 || c.MCLKCycles != 2 {
		return fmt.Errorf("i2s: %d cycles per bit clock period and %d per master clock period: the port's programs make 8 and 2: %w",
			c.BCKCycles, c.MCLKCycles, devices.ErrNotSupported)
	}
	return nil
}

// CheckSystemClock reports whether the system clock the chip runs at (got, Hz) is the one the plan is made for. The port never changes the
// system clock itself: the program does it once, before it opens the port (SetSystemClock), and Configure only checks.
func (c Clock) CheckSystemClock(got uint32) error {
	if got != c.SysHz {
		return fmt.Errorf("i2s: the plan is made for a %d Hz system clock and it is %d Hz: set it first (SetSystemClock) or pick a plan for it: %w",
			c.SysHz, got, devices.ErrInvalidState)
	}
	return nil
}

// PLL is a setting of the RP2040's system PLL: the 12 MHz crystal (reference divider 1) times FB (VCO), divided by Post1 then Post2.
type PLL struct {
	FB, Post1, Post2 uint32
}

// Limits of the RP2040's PLL.
const (
	// CrystalHz is the board crystal the PLL is fed from.
	CrystalHz = 12_000_000
	pllVCOMin = 750_000_000
	pllVCOMax = 1_600_000_000
	// MaxSysHz is the fastest system clock: the clock TinyGo runs the chip at.
	MaxSysHz = 200_000_000
)

// VCOHz is the oscillator frequency.
func (p PLL) VCOHz() uint32 { return CrystalHz * p.FB }

// SysHz is the system clock the PLL makes.
func (p PLL) SysHz() uint32 { return p.VCOHz() / (p.Post1 * p.Post2) }

func (p PLL) validate() error {
	if p.FB < 16 || p.FB > 320 || p.Post1 < 1 || p.Post1 > 7 || p.Post2 < 1 || p.Post2 > p.Post1 {
		return fmt.Errorf("i2s: PLL %+v is outside the chip's divider ranges: %w", p, devices.ErrInvalidValue)
	}
	if v := p.VCOHz(); v < pllVCOMin || v > pllVCOMax {
		return fmt.Errorf("i2s: PLL %+v: VCO %d Hz is outside %d to %d: %w", p, v, pllVCOMin, pllVCOMax, devices.ErrInvalidValue)
	}
	return nil
}

// Row is a clock plan with the name it has in the options table.
type Row struct {
	Name  string
	Clock Clock
}

// The rows of the sample rate options. D is the default, the owner's choice; B keeps TinyGo's system clock and changes nothing else on the chip.
var (
	// RowB: 200 MHz, no PLL change, divider 8: fs 48,828.125 Hz (+1.7 % on 48 kHz), MCLK 12.5 MHz.
	RowB = Clock{SysHz: 200_000_000, Div: 8, MCLKCycles: 2, BCKCycles: 8}
	// RowC: 196.5 MHz (12 x 131 / (4 x 2)), divider 8: fs 47,973.633 Hz, MCLK 12.281 MHz.
	RowC = Clock{PLL: PLL{FB: 131, Post1: 4, Post2: 2}, SysHz: 196_500_000, Div: 8, MCLKCycles: 2, BCKCycles: 8}
	// RowD: 196.8 MHz (12 x 82 / (5 x 1)), divider 8: fs 48,046.875 Hz, MCLK 12.3 MHz.
	RowD = Clock{PLL: PLL{FB: 82, Post1: 5, Post2: 1}, SysHz: 196_800_000, Div: 8, MCLKCycles: 2, BCKCycles: 8}
	// RowE: 172 MHz (12 x 86 / (6 x 1)), divider 7: fs 47,991.071 Hz, MCLK 12.286 MHz.
	RowE = Clock{PLL: PLL{FB: 86, Post1: 6, Post2: 1}, SysHz: 172_000_000, Div: 7, MCLKCycles: 2, BCKCycles: 8}
	// RowF: 61.44 MHz (12 x 128 / (5 x 5)), divider 1, MCLK in 5 cycles and BCK in 20: fs exactly 48,000 Hz, MCLK 12.288 MHz. The port's
	// programs do not run it (Supported): it needs a 20-cycle bit clock and a 5-cycle master clock program.
	RowF = Clock{PLL: PLL{FB: 128, Post1: 5, Post2: 5}, SysHz: 61_440_000, Div: 1, MCLKCycles: 5, BCKCycles: 20}
)

// Rows lists the options in table order.
var Rows = []Row{{"B", RowB}, {"C", RowC}, {"D", RowD}, {"E", RowE}, {"F", RowF}}
