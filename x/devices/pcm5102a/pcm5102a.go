// Package pcm5102a is the PCM5102A stereo 32-bit DAC as an I2S transmitter. The chip needs no master clock: with SCK tied low it makes its
// own from BCK, and BCK is 64 fs from the peripheral. This driver only tells the peripheral where the chip's data input is and how the chip
// frames it. It owns the data pin.
//
// The chip is configured by pins, not by registers, so the driver cannot set the format: it states the straps it expects (Straps) and the
// board has to match them. The straps below are the module pads as the datasheet names them; check them against the datasheet of the
// converter on the module before wiring.
package pcm5102a

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// Config is the chip as the board wires it.
type Config struct {
	// DIN is the peripheral's output pin, the chip's data input.
	DIN i2s.Pin
	// Format is the framing the FMT pin selects: i2s.Philips (FMT low) or i2s.LeftJustified (FMT high). The zero value is Philips.
	Format i2s.Format
}

// Straps are the levels the chip's configuration pins must have for the driver's setup. A true level is high.
type Straps struct {
	FMT  bool // 0: I2S; 1: left-justified
	SCK  bool // 0: no master clock, the chip's PLL locks to BCK (BCK 3.072 MHz at 48 kHz is inside its range)
	XSMT bool // 1: soft mute released
	FLT  bool // 0: normal latency filter (either works with the driver)
	DEMP bool // 0: de-emphasis off
}

// String lists the straps the way a board's builder reads them.
func (s Straps) String() string {
	b := func(v bool) string {
		if v {
			return "1"
		}
		return "0"
	}
	return "FMT=" + b(s.FMT) + " SCK=" + b(s.SCK) + " XSMT=" + b(s.XSMT) + " FLT=" + b(s.FLT) + " DEMP=" + b(s.DEMP)
}

// DAC is the transmitter as the peripheral sees it.
type DAC struct {
	cfg Config
}

// New declares the chip's data line on the peripheral: its pin and its format. It needs no master clock. Call it before the peripheral's
// Configure.
func New(port i2s.Lines, cfg Config) (*DAC, error) {
	if cfg.DIN == i2s.NoPin {
		return nil, fmt.Errorf("pcm5102a: no data pin: %w", devices.ErrInvalidValue)
	}
	if cfg.Format > i2s.LeftJustified {
		return nil, fmt.Errorf("pcm5102a: format %d: %w", cfg.Format, devices.ErrInvalidValue)
	}
	if err := port.SetTX(i2s.TXLine{Pin: cfg.DIN, Format: cfg.Format}); err != nil {
		return nil, fmt.Errorf("pcm5102a: %w", err)
	}
	return &DAC{cfg: cfg}, nil
}

// Format is the framing the chip is expected to receive.
func (d *DAC) Format() i2s.Format { return d.cfg.Format }

// Straps are the levels the board must give the chip's pins.
func (d *DAC) Straps() Straps {
	return Straps{FMT: d.cfg.Format == i2s.LeftJustified, XSMT: true}
}
