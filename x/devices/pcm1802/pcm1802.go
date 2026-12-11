// Package pcm1802 is the PCM1802 stereo 24-bit ADC as an I2S receiver. The chip is a slave: the I2S peripheral makes its master clock
// (256 fs), bit clock (64 fs) and word clock; this device only tells the peripheral where the chip's data output is, how the chip frames
// it, and that it needs a master clock. It owns the data pin.
//
// The chip is configured by pins, not by registers, so the device cannot set the format: it states the straps it expects (Straps) and the
// board has to match them. The straps below are the module pads as the datasheet names them; check them against the datasheet of the
// converter on the module before wiring.
package pcm1802

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/i2s"
)

// Config is the chip as the board wires it.
type Config struct {
	// DOUT is the peripheral's input pin, the chip's data output. MCLK is the pin the chip's master clock input (SCKI) is wired to:
	// the peripheral drives it with 256 fs.
	DOUT, MCLK i2s.Pin
	// Format is the framing the chip's FMT pins select: i2s.LeftJustified (FMT1 = 0, FMT0 = 0: the module's pads open) or i2s.Philips
	// (FMT0 high). The zero value is Philips.
	Format i2s.Format
}

// Straps are the levels the chip's configuration pins must have for the device's setup. A true level is high.
type Straps struct {
	MODE1, MODE0 bool // 0, 0: slave mode, master clock 256 fs (the chip also takes 384, 512 and 768 fs)
	FMT1, FMT0   bool // 0, 0: 24-bit left-justified; 0, 1: 24-bit I2S
	OSR          bool // 0: oversampling 64x, the right one for 256 fs
	BYPAS        bool // 0: the high-pass filter on (1 bypasses it: a DC offset stays)
	FSYNC        bool // 1: tied high; the chip then takes its frame from LRCK and BCK
	PDWN         bool // 1: powered
}

// String lists the straps the way a board's builder reads them.
func (s Straps) String() string {
	b := func(v bool) string {
		if v {
			return "1"
		}
		return "0"
	}
	return "MODE1:0=" + b(s.MODE1) + b(s.MODE0) + " FMT1:0=" + b(s.FMT1) + b(s.FMT0) + " OSR=" + b(s.OSR) + " BYPAS=" + b(s.BYPAS) + " FSYNC=" + b(s.FSYNC) + " PDWN=" + b(s.PDWN)
}

// ADC is the receiver as the peripheral sees it.
type ADC struct {
	cfg Config
}

// New declares the chip's data line on the peripheral: its pin, its format, and the 256 fs master clock it needs. Call it before the
// peripheral's Configure.
func New(port i2s.Lines, cfg Config) (*ADC, error) {
	if cfg.DOUT == i2s.NoPin || cfg.MCLK == i2s.NoPin {
		return nil, fmt.Errorf("pcm1802: no data pin or no master clock pin: %w", devices.ErrInvalidValue)
	}
	if cfg.Format > i2s.LeftJustified {
		return nil, fmt.Errorf("pcm1802: format %d: %w", cfg.Format, devices.ErrInvalidValue)
	}
	if err := port.SetRX(i2s.RXLine{Pin: cfg.DOUT, Format: cfg.Format, MCLK: i2s.MCLKRatio, MCLKPin: cfg.MCLK}); err != nil {
		return nil, fmt.Errorf("pcm1802: %w", err)
	}
	return &ADC{cfg: cfg}, nil
}

// Format is the framing the chip is expected to send.
func (a *ADC) Format() i2s.Format { return a.cfg.Format }

// Straps are the levels the board must give the chip's pins.
func (a *ADC) Straps() Straps {
	return Straps{FMT0: a.cfg.Format == i2s.Philips, FSYNC: true, PDWN: true}
}
