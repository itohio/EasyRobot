package i2s

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/sysfreq"
)

// Clock is the clock plan of the port: the system clock it was derived from, the integer divider of it that feeds every state machine (they
// start together), and how many state machine cycles one master clock period and one bit clock period take. Everything else is derived: a
// frame is 64 bit clock periods, MCLK is 256 fs and BCK 64 fs exactly.
//
// The port does not own the system clock: it reads it (sysfreq.Hz, which only reads) and Config.Resolve derives the divider from it, or refuses when no
// integer divider makes the rate that was asked for. The sample rate is what the divider makes (FSHz), not what was asked: whatever depends on
// it (a filter cutoff, a tone, a time in seconds) is designed from the port's SampleRate.
type Clock struct {
	// SysHz is the system clock the plan runs at, as it was read.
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

// The cycles the port's state machine programs take: 8 per bit clock period and 2 per master clock period.
const (
	portBCKCycles  = 8
	portMCLKCycles = 2
)

// Resolve derives the clock plan for the system clock sysHz (what sysfreq.Hz reads): the integer divider nearest to the rate asked
// for, and the plan it makes, or an error when that divider makes a rate further than MaxErrorPPM from SampleRate (or there is none: the
// system clock is too slow or too fast for the rate). It chooses nothing else and falls back to nothing.
func (c Config) Resolve(sysHz uint32) (Clock, error) {
	if err := c.Validate(); err != nil {
		return Clock{}, err
	}
	if sysHz == 0 || sysHz > sysfreq.MaxHz {
		return Clock{}, fmt.Errorf("i2s: system clock %d Hz: %w", sysHz, devices.ErrInvalidValue)
	}
	perDiv := uint64(c.SampleRate) * bitsPerFrame * portBCKCycles // system clock cycles in a second per unit of divider, at the asked rate
	div := (uint64(sysHz) + perDiv/2) / perDiv
	if div < 1 || div > 0xFFFF {
		return Clock{}, fmt.Errorf("i2s: no divider of the %d Hz system clock makes %d Hz (it would be %d, the chip takes 1 to 65535): %w",
			sysHz, c.SampleRate, div, devices.ErrInvalidValue)
	}
	have := div * perDiv // the system clock at which this divider makes the rate exactly
	diff := max(uint64(sysHz), have) - min(uint64(sysHz), have)
	if ppm := diff * 1_000_000 / have; ppm > uint64(c.MaxErrorPPM) {
		return Clock{}, fmt.Errorf("i2s: the %d Hz system clock with divider %d makes %.3f Hz, %d ppm from the %d Hz asked (at most %d ppm): %w",
			sysHz, div, float64(sysHz)/float64(div*bitsPerFrame*portBCKCycles), ppm, c.SampleRate, c.MaxErrorPPM, devices.ErrInvalidValue)
	}
	return Clock{SysHz: sysHz, Div: uint32(div), MCLKCycles: portMCLKCycles, BCKCycles: portBCKCycles}, nil
}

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

// Validate checks the arithmetic of a plan, on any platform: an integer divider in range, and whole cycle counts that make MCLK 256 fs and
// BCK 64 fs.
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
	if c.SysHz == 0 || c.SysHz > sysfreq.MaxHz {
		return fmt.Errorf("i2s: system clock %d Hz: %w", c.SysHz, devices.ErrInvalidValue)
	}
	return nil
}
