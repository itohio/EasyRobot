package uc8179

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

// Controller commands (UC81xx class; on this board BUSY is low while one
// runs). The full update follows the vendor's global refresh: panel and power
// setup, both frames, the five GC tables, then the auto sequence (power on,
// refresh, power off).
const (
	cmdPanelSetting = 0x00
	cmdPowerSetting = 0x01
	cmdPowerOn      = 0x04 // `pon` and the fast/partial-update power-up
	cmdBoosterStart = 0x06
	cmdDeepSleep    = 0x07
	cmdDataOld      = 0x10
	cmdRefresh      = 0x12 // `probe`, `soft` and the fast/window updates
	cmdDataNew      = 0x13
	cmdAutoSequence = 0x17
	cmdLUTVCOM      = 0x20 // first of the five tables, 0x20–0x24
	cmdPLL          = 0x30
	cmdVCOMInterval = 0x50
	cmdTCON         = 0x60
	cmdResolution   = 0x61
	cmdVCOMDC       = 0x82
	cmdPowerSaving  = 0xE3
)

// checkA5 is the parameter deep sleep and the auto sequence (power on,
// refresh, power off) require.
const checkA5 = 0xA5

// gcTables are the vendor's GC full-update tables for 0x20–0x24 (VCOM, WW,
// BW, WB, BB), 42 bytes each. Each is one group of six, header 0x01, four
// phases in bytes 1 to 4 and a repeat of 1 in byte 5, then a seventh byte 0x01
// that starts a second group which stops at once. WW and BW are VDH 20, GND 10,
// VDL 20 frames (0x54, 0x0A, 0x94) and WB and BB the reverse, so the page is
// charge-balanced; VCOM is GND for the same 50 frames (0x14, 0x0A, 0x14).
var gcTables = [5][42]byte{
	{0x01, 0x14, 0x0A, 0x14, 0x00, 0x01, 0x01},
	{0x01, 0x54, 0x0A, 0x94, 0x00, 0x01, 0x01},
	{0x01, 0x54, 0x0A, 0x94, 0x00, 0x01, 0x01},
	{0x01, 0x94, 0x0A, 0x54, 0x00, 0x01, 0x01},
	{0x01, 0x94, 0x0A, 0x54, 0x00, 0x01, 0x01},
}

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

// Device drives the panel controller over 4-wire SPI with a software CS.
// The name is historical: the controller answers like a UC81xx-class part.
// On this board BUSY reads high when the controller is idle and low while a
// command runs.
type Device struct {
	SPI   SPI
	CS    OutPin
	DC    OutPin
	Reset OutPin
	Busy  InPin
	Delay func(time.Duration)

	// Boot and Fast serve the update methods (Update, Configure and the rest of
	// api.go): Boot powers the panel up and Fast keeps the fast-update state. They
	// are pointers, set by the caller, so that a firmware that only draws full
	// frames carries 8 bytes of them and not the updater's few hundred.
	Boot *Boot
	Fast *FastUpdater

	hz  uint32 // SPI clock set with SetSPIHz; 0 is SPIHzDefault
	one [1]byte
	par [5]byte
	row [RowBytes]byte
}

// FullFrame draws a whole frame with the vendor's full update on a controller
// that has just been reset: row(y, dst) fills the RowBytes of row y (bit 1
// white, 0 black). It waits up to 1 s for BUSY high (the reset busy over; a
// command sent inside it is dropped), sends the panel and power setup, an
// all-white old frame, the new frame and the five GC tables, starts the auto
// sequence (power on, refresh, power off) and waits up to 15 s for BUSY to go
// low and back high, then puts the controller in deep sleep. It returns how
// many 1 ms samples BUSY read low after the auto sequence started. A BUSY
// still low after the reset sends nothing and is ErrBusy, as is a refresh
// that never pulls BUSY low; deep sleep follows a failed refresh too.
func (d *Device) FullFrame(row func(y int, dst []byte)) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.setup(vcomIntervalFull)
	d.writeRAM(cmdDataOld, whiteRow)
	d.writeRAM(cmdDataNew, row)
	d.writeTables(&gcTables)
	d.command(cmdAutoSequence, checkA5)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdDeepSleep, checkA5)
	return refreshLowMs, err
}

// VCOM and data interval settings of the full and the partial update.
const (
	vcomIntervalFull    = 0x97
	vcomIntervalPartial = 0xD7
)

// setup sends the vendor's panel, power, booster, clock, resolution, VCOM,
// TCON and power-saving settings, with the given VCOM and data interval.
func (d *Device) setup(vcomInterval byte) { d.setupWith(vcomInterval, DefaultSetup) }

// Setup is the part of the setup stream the frame-rate probe varies: the
// parameters of the panel setting (R00H) and of the PLL control (R30H).
type Setup struct {
	Panel []byte // 1 or 2 bytes
	FRS   byte   // the PLL control's frame-rate setting
}

// DefaultSetup is the setup every update sends: the two panel-setting bytes
// 3F 4D and the PLL byte 09.
var DefaultSetup = Setup{Panel: []byte{0x3F, 0x4D}, FRS: 0x09}

// setupWith is setup with the panel-setting and PLL parameters of s.
func (d *Device) setupWith(vcomInterval byte, s Setup) {
	d.command(cmdPanelSetting, s.Panel...)
	d.command(cmdPowerSetting, 0x03, 0x10, 0x3F, 0x3F, 0x03)
	d.command(cmdBoosterStart, 0x96, 0x96, 0x29)
	d.command(cmdPLL, s.FRS)
	d.command(cmdResolution, Width>>8, Width&0xFF, Height>>8, Height&0xFF)
	d.command(cmdVCOMDC, 0x05)
	d.command(cmdVCOMInterval, vcomInterval)
	d.command(cmdTCON, 0x22)
	d.command(cmdPowerSaving, 0x88)
}

// writeTables sends the five 42-byte tables on 0x20–0x24.
func (d *Device) writeTables(tables *[5][42]byte) {
	for i := range tables {
		d.command(cmdLUTVCOM + byte(i))
		d.data(tables[i][:])
	}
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
func (d *Device) pulseReset() {
	d.CS.High()
	d.Reset.High()
	d.Delay(10 * time.Millisecond)
	d.Reset.Low()
	d.Delay(10 * time.Millisecond)
	d.Reset.High()
	d.Delay(10 * time.Millisecond)
}

// writeRAM sends every row of the frame into one RAM after cmd.
func (d *Device) writeRAM(cmd byte, row func(y int, dst []byte)) {
	d.writeRows(cmd, Height, row)
}

// writeRows sends the first n rows into one RAM after cmd.
func (d *Device) writeRows(cmd byte, n int, row func(y int, dst []byte)) {
	d.command(cmd)
	for y := range n {
		row(y, d.row[:])
		d.data(d.row[:])
	}
}

// command sends one command byte (D/C low) and up to five parameters (D/C
// high). Parameters are copied so the variadic slice stays on the stack.
func (d *Device) command(cmd byte, params ...byte) {
	d.DC.Low()
	d.CS.Low()
	d.one[0] = cmd
	d.SPI.Tx(d.one[:], nil)
	d.CS.High()
	if n := copy(d.par[:], params); n > 0 {
		d.data(d.par[:n])
	}
}

func (d *Device) data(p []byte) {
	d.DC.High()
	d.CS.Low()
	d.SPI.Tx(p, nil)
	d.CS.High()
}

// waitLow polls BUSY every millisecond for at most timeoutMs until it reads
// low. Only `probe` uses it; it keeps the wait the first firmware used.
func (d *Device) waitLow(timeoutMs int) error {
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
func (d *Device) waitHigh(timeoutMs int) error {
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
func (d *Device) waitPulse(timeoutMs int) (lowMs int, err error) {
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
