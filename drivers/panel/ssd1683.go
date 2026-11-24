package panel

import (
	"errors"
	"time"
)

// Glass geometry of the CrowPanel 4.2": 400×300, one bit per pixel, MSB left.
const (
	Width    = 400
	Height   = 300
	RowBytes = Width / 8
)

// SSD1683 commands used by the full update.
const (
	cmdDeepSleep      = 0x10
	cmdDataEntry      = 0x11
	cmdSoftReset      = 0x12
	cmdActivate       = 0x20
	cmdUpdateControl1 = 0x21
	cmdUpdateControl2 = 0x22
	cmdWriteBW        = 0x24
	cmdWriteOld       = 0x26
	cmdBorder         = 0x3C
	cmdRAMXRange      = 0x44
	cmdRAMYRange      = 0x45
	cmdRAMXCounter    = 0x4E
	cmdRAMYCounter    = 0x4F
)

// updateFull loads the OTP waveform and runs a full refresh (clock, analog,
// temperature, LUT, display, power off).
const updateFull = 0xF7

// Busy timeouts in milliseconds. A full refresh takes a few seconds.
const (
	resetTimeoutMs   = 1000
	refreshTimeoutMs = 15000
)

// ErrBusy means the controller's BUSY line never released.
var ErrBusy = errors.New("panel: BUSY never released")

// OutPin is an output pin (machine.Pin satisfies it).
type OutPin interface {
	High()
	Low()
}

// InPin is an input pin (machine.Pin satisfies it).
type InPin interface {
	Get() bool
}

// SPI writes bytes on the bus (*machine.SPI satisfies it).
type SPI interface {
	Tx(w, r []byte) error
}

// SSD1683 drives the panel controller over 4-wire SPI with a software CS.
// On this board BUSY reads high when the controller is idle and low while a
// command runs.
type SSD1683 struct {
	SPI   SPI
	CS    OutPin
	DC    OutPin
	Reset OutPin
	Busy  InPin
	Delay func(time.Duration)

	one [1]byte
	par [4]byte
	row [RowBytes]byte
}

// FullFrame draws a whole frame with the full update on a controller that
// has just been reset: row(y, dst) fills the RowBytes of row y (bit 1 white,
// 0 black). The first command goes out without waiting for BUSY. After the
// refresh it waits for BUSY to go low and back high, up to 15 s; a BUSY that
// never goes low is not an error. The controller ends in deep sleep; the
// picture stays on the glass. It fails only when BUSY stays low.
func (d *SSD1683) FullFrame(row func(y int, dst []byte)) error {
	if err := d.init(); err != nil {
		return err
	}
	d.writeRAM(cmdWriteBW, row)
	d.writeRAM(cmdWriteOld, row)
	d.command(cmdUpdateControl2, updateFull)
	d.command(cmdActivate)
	if err := d.waitRefresh(refreshTimeoutMs); err != nil {
		return err
	}
	d.command(cmdDeepSleep, 0x01)
	return nil
}

// init sends the soft reset and sets the whole-glass RAM window.
func (d *SSD1683) init() error {
	d.command(cmdSoftReset)
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return err
	}
	d.command(cmdUpdateControl1, 0x40, 0x00) // red RAM bypassed as 0, normal BW RAM
	d.command(cmdBorder, 0x05)
	d.command(cmdDataEntry, 0x03) // X then Y increment
	d.command(cmdRAMXRange, 0x00, RowBytes-1)
	d.command(cmdRAMYRange, 0x00, 0x00, (Height-1)&0xFF, (Height-1)>>8)
	d.command(cmdRAMXCounter, 0x00)
	d.command(cmdRAMYCounter, 0x00, 0x00)
	return d.waitHigh(resetTimeoutMs)
}

// pulseReset raises CS and pulses RES high, low, high, 10 ms each.
func (d *SSD1683) pulseReset() {
	d.CS.High()
	d.Reset.High()
	d.Delay(10 * time.Millisecond)
	d.Reset.Low()
	d.Delay(10 * time.Millisecond)
	d.Reset.High()
	d.Delay(10 * time.Millisecond)
}

// writeRAM sends every row of the frame into one RAM after cmd.
func (d *SSD1683) writeRAM(cmd byte, row func(y int, dst []byte)) {
	d.command(cmd)
	for y := range Height {
		row(y, d.row[:])
		d.data(d.row[:])
	}
}

// command sends one command byte (D/C low) and up to four parameters (D/C
// high). Parameters are copied so the variadic slice stays on the stack.
func (d *SSD1683) command(cmd byte, params ...byte) {
	d.DC.Low()
	d.CS.Low()
	d.one[0] = cmd
	d.SPI.Tx(d.one[:], nil)
	d.CS.High()
	if n := copy(d.par[:], params); n > 0 {
		d.data(d.par[:n])
	}
}

func (d *SSD1683) data(p []byte) {
	d.DC.High()
	d.CS.Low()
	d.SPI.Tx(p, nil)
	d.CS.High()
}

// waitLow polls BUSY every millisecond for at most timeoutMs until it reads
// low. Only `probe` uses it; it keeps the wait the first firmware used.
func (d *SSD1683) waitLow(timeoutMs int) error {
	for range timeoutMs {
		if !d.Busy.Get() {
			return nil
		}
		d.Delay(time.Millisecond)
	}
	if !d.Busy.Get() {
		return nil
	}
	return ErrBusy
}

// waitHigh polls BUSY every millisecond for at most timeoutMs until it reads
// high (idle).
func (d *SSD1683) waitHigh(timeoutMs int) error {
	for range timeoutMs {
		if d.Busy.Get() {
			return nil
		}
		d.Delay(time.Millisecond)
	}
	if d.Busy.Get() {
		return nil
	}
	return ErrBusy
}

// waitRefresh polls BUSY every millisecond for at most timeoutMs, returning
// once it has read low and then high again. A BUSY that never reads low within
// the time is not an error; one still low at the end is.
func (d *SSD1683) waitRefresh(timeoutMs int) error {
	seenLow := false
	for range timeoutMs {
		if !d.Busy.Get() {
			seenLow = true
		} else if seenLow {
			return nil
		}
		d.Delay(time.Millisecond)
	}
	if seenLow && !d.Busy.Get() {
		return ErrBusy
	}
	return nil
}
