package i2s

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// clocksPerFrame is the state machine clocks in one frame: 64 BCK periods of 8 clocks. The master clock toggles
// every state machine clock, which makes it 256 fs.
const clocksPerFrame = 512

// toleranceDiv: a rate is accepted when it is within 1/toleranceDiv of the request (0.2 %).
const toleranceDiv = 500

// Clock is the clock plan of a stream: one integer divider of one system clock. Nothing in it is fractional.
type Clock struct {
	SysHz uint32 // the system clock the state machines run from
	Div   uint32 // integer divider of SysHz for all state machines, 1 to 65535
}

// FSMilliHz is the frame rate (LRCK) in millihertz: SysHz / (512 * Div).
func (c Clock) FSMilliHz() uint64 { return uint64(c.SysHz) * 1000 / (clocksPerFrame * uint64(c.Div)) }

// BCKMilliHz is the bit clock, 64 fs, in millihertz.
func (c Clock) BCKMilliHz() uint64 { return uint64(c.SysHz) * 1000 / (8 * uint64(c.Div)) }

// MCLKMilliHz is the master clock, 256 fs, in millihertz.
func (c Clock) MCLKMilliHz() uint64 { return uint64(c.SysHz) * 1000 / (2 * uint64(c.Div)) }

// FSHz is the frame rate in Hz, exactly as the divider makes it (48,046.875 for sys 196.8 MHz and divider 8): what a filter or a tone
// is designed from. FS is the same rounded to whole Hz, for a banner.
func (c Clock) FSHz() float64 { return float64(c.SysHz) / (clocksPerFrame * float64(c.Div)) }

// FS is the frame rate in Hz, rounded.
func (c Clock) FS() uint32 { return uint32((c.FSMilliHz() + 500) / 1000) }

// String says the plan the way a boot banner should: the system clock, the divider and the rates.
func (c Clock) String() string {
	return fmt.Sprintf("sys %d Hz / %d = state machine clock %d Hz; fs %d.%03d Hz, BCK %d Hz, MCLK %d Hz",
		c.SysHz, c.Div, c.SysHz/c.Div, c.FSMilliHz()/1000, c.FSMilliHz()%1000, (c.BCKMilliHz()+500)/1000, (c.MCLKMilliHz()+500)/1000)
}

// PlanClock returns the clock plan for sysHz and a sample rate fs: the integer divider nearest to
// sysHz / (512 fs). It is an error when that divider is out of range or its rate is more than 0.2 % from fs.
func PlanClock(sysHz, fs uint32) (Clock, error) {
	if fs == 0 || sysHz == 0 {
		return Clock{}, fmt.Errorf("i2s: sample rate %d at system clock %d Hz: %w", fs, sysHz, devices.ErrInvalidValue)
	}
	den := clocksPerFrame * uint64(fs)
	div := (uint64(sysHz) + den/2) / den
	if div < 1 || div > 0xFFFF {
		return Clock{}, fmt.Errorf("i2s: %d Hz is out of reach at a system clock of %d Hz (divider %d): %w", fs, sysHz, div, devices.ErrInvalidValue)
	}
	c := Clock{SysHz: sysHz, Div: uint32(div)}
	want, got := uint64(fs)*1000, c.FSMilliHz()
	diff := want - got
	if got > want {
		diff = got - want
	}
	if diff*toleranceDiv > want {
		return Clock{}, fmt.Errorf("i2s: no integer divider of %d Hz makes %d Hz within 0.2 %% (nearest: divider %d, %d.%03d Hz): %w",
			sysHz, fs, div, got/1000, got%1000, devices.ErrInvalidValue)
	}
	return c, nil
}

// PLL is a setting of the RP2040's system PLL: the 12 MHz crystal times FB (VCO), divided by Post1 then Post2.
type PLL struct {
	FB, Post1, Post2 uint32
}

// Limits of the RP2040's PLL and of the search.
const (
	// CrystalHz is the board crystal the PLL is fed from.
	CrystalHz = 12_000_000
	pllVCOMin = 750_000_000
	pllVCOMax = 1_600_000_000
	// MaxSysHz is the fastest system clock PLLFor returns, the clock TinyGo runs the chip at.
	MaxSysHz = 200_000_000
	// minSysHz keeps the CPU fast enough for audio work.
	minSysHz = 100_000_000
)

// VCOHz is the oscillator frequency.
func (p PLL) VCOHz() uint32 { return CrystalHz * p.FB }

// SysHz is the system clock the PLL makes.
func (p PLL) SysHz() uint32 { return p.VCOHz() / (p.Post1 * p.Post2) }

// PLLFor finds the PLL setting whose system clock makes fs with an integer divider, within 0.2 %. Among the settings
// that do it returns the fastest system clock (at most MaxSysHz), then the smallest rate error, then the highest VCO.
// It is the way to a rate the default system clock cannot make: at 200 MHz no integer divider gives 48 kHz.
func PLLFor(fs uint32) (PLL, Clock, error) {
	var best PLL
	var bestClock Clock
	var bestErr uint64
	found := false
	for fb := uint32(16); fb <= 320; fb++ {
		vco := uint64(CrystalHz) * uint64(fb)
		if vco < pllVCOMin || vco > pllVCOMax {
			continue
		}
		for p1 := uint32(1); p1 <= 7; p1++ {
			for p2 := uint32(1); p2 <= p1; p2++ {
				p := PLL{FB: fb, Post1: p1, Post2: p2}
				sys := p.SysHz()
				if sys < minSysHz || sys > MaxSysHz {
					continue
				}
				c, err := PlanClock(sys, fs)
				if err != nil {
					continue
				}
				want, got := uint64(fs)*1000, c.FSMilliHz()
				e := want - got
				if got > want {
					e = got - want
				}
				better := !found || sys > bestClock.SysHz ||
					(sys == bestClock.SysHz && (e < bestErr || (e == bestErr && p.VCOHz() > best.VCOHz())))
				if better {
					best, bestClock, bestErr, found = p, c, e, true
				}
			}
		}
	}
	if !found {
		return PLL{}, Clock{}, fmt.Errorf("i2s: no system clock between %d and %d Hz makes %d Hz with an integer divider: %w", minSysHz, MaxSysHz, fs, devices.ErrInvalidValue)
	}
	return best, bestClock, nil
}
