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

// Controller commands of the full update. They are the UC81xx-class command
// set: on this board power-on holds BUSY low for about 300 ms, which the
// SSD1683 commands never did.
const (
	cmdPowerOff  = 0x02
	cmdPowerOn   = 0x04
	cmdDeepSleep = 0x07
	cmdDataOld   = 0x10
	cmdRefresh   = 0x12
	cmdDataNew   = 0x13
)

// deepSleepCheck is the parameter deep sleep requires.
const deepSleepCheck = 0xA5

// Busy timeouts in milliseconds. A full refresh takes a few seconds.
const (
	resetTimeoutMs   = 1000
	powerTimeoutMs   = 1000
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
// The name is historical: the controller answers like a UC81xx-class part.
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
// 0 black). It waits up to 1 s for BUSY high (the reset busy over; a command
// sent inside it is dropped), powers the controller on, sends an all-white
// old frame and the new frame, refreshes, and waits up to 15 s for BUSY to go
// low and back high. It returns how many 1 ms samples BUSY read low during the
// refresh. A BUSY still low after the reset sends nothing and is ErrBusy, as
// is a refresh that never pulls BUSY low. Power off and deep sleep follow the
// refresh even when it failed; the picture stays on the glass.
func (d *SSD1683) FullFrame(row func(y int, dst []byte)) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.command(cmdPowerOn)
	if err := d.waitHigh(powerTimeoutMs); err != nil {
		return 0, err
	}
	d.writeRAM(cmdDataOld, whiteRow)
	d.writeRAM(cmdDataNew, row)
	d.command(cmdRefresh)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdPowerOff)
	offErr := d.waitHigh(powerTimeoutMs)
	d.command(cmdDeepSleep, deepSleepCheck)
	if err == nil {
		err = offErr
	}
	return refreshLowMs, err
}

// whiteRow fills one all-white row.
func whiteRow(_ int, dst []byte) {
	for i := range dst {
		dst[i] = 0xFF
	}
}

// AppendFull appends the pattern full answer line, newline included:
// "ok full low_ms=<n>" or "err busy low_ms=<n>", n being the refresh's low time.
func AppendFull(dst []byte, refreshLowMs int, err error) []byte {
	if err != nil {
		dst = append(dst, "err busy low_ms="...)
	} else {
		dst = append(dst, "ok full low_ms="...)
	}
	dst = appendUint(dst, uint(refreshLowMs))
	return append(dst, '\n')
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

// waitPulse polls BUSY every millisecond for at most timeoutMs, returning once
// it has read low and then high again, with the number of low reads. A BUSY
// that never reads low, or is still low at the end, is ErrBusy.
func (d *SSD1683) waitPulse(timeoutMs int) (lowMs int, err error) {
	for range timeoutMs {
		if !d.Busy.Get() {
			lowMs++
		} else if lowMs > 0 {
			return lowMs, nil
		}
		d.Delay(time.Millisecond)
	}
	return lowMs, ErrBusy
}
