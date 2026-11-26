package uc8179

import "time"

// The exported low-level seam of SSD1683, for code that talks to the
// controller from another package (the bring-up probes and the ladder, as they
// move out of this one). Each method is the unexported primitive of the same
// name, unchanged: the driver's own code keeps calling those.

// SendCommand sends one command byte (D/C low) and up to five parameters
// (D/C high), with CS held low around each write.
func (d *SSD1683) SendCommand(cmd byte, params ...byte) { d.command(cmd, params...) }

// SendData sends p with D/C high.
func (d *SSD1683) SendData(p []byte) { d.data(p) }

// WaitHigh polls BUSY every millisecond for at most timeoutMs until it reads
// high (idle); ErrBusy if it never does.
func (d *SSD1683) WaitHigh(timeoutMs int) error { return d.waitHigh(timeoutMs) }

// WaitLow polls BUSY every millisecond for at most timeoutMs until it reads
// low; ErrBusy if it never does.
func (d *SSD1683) WaitLow(timeoutMs int) error { return d.waitLow(timeoutMs) }

// WaitPulse polls BUSY every millisecond for at most timeoutMs, returning once
// it has read low and then high again, with the number of low reads; ErrBusy if
// BUSY never reads low or is still low at the end.
func (d *SSD1683) WaitPulse(timeoutMs int) (lowMs int, err error) { return d.waitPulse(timeoutMs) }

// The controller's commands, limits and tables the code outside this package
// needs, as exported names of the constants and tables above (one value of
// each), and the primitives that write planes and tables.
const (
	CmdDataOld          = cmdDataOld
	CmdDataNew          = cmdDataNew
	CmdPowerOn          = cmdPowerOn
	CmdRefresh          = cmdRefresh
	CmdAutoSequence     = cmdAutoSequence
	CheckA5             = checkA5
	CmdPartialWindow    = cmdPartialWindow
	CmdPartialIn        = cmdPartialIn
	CmdPartialOut       = cmdPartialOut
	ResetTimeoutMs      = resetTimeoutMs
	RefreshTimeoutMs    = refreshTimeoutMs
	VCOMIntervalPartial = vcomIntervalPartial
	PathStepFrames      = pathStepFrames
	PathClearFrames     = pathClearFrames
)

// PathDUTables is the fast update's default step tables (12-frame clearing
// drive, 3-frame black drive): a pointer to the driver's own table, not a copy.
func PathDUTables() *[5][42]byte { return &pathDUTables }

// WhiteRow fills one all-white row.
func WhiteRow(y int, dst []byte) { whiteRow(y, dst) }

// SetPTL sets the partial window FastPTL returns: x0–x1, y0–y1, the start's low
// three bits zero and the end's set, scanning inside and outside it.
func SetPTL(x0, x1, y0, y1 int16) { setPTL(x0, x1, y0, y1) }

// FastPTL is the nine bytes of the partial window (command 0x90) the last
// SetPTL (or a fast update) set.
func FastPTL() *[9]byte { return &fastPTL }

// WriteRAM sends every row of a frame into one RAM after cmd: row(y, dst) fills
// the RowBytes of row y.
func (d *SSD1683) WriteRAM(cmd byte, row func(y int, dst []byte)) { d.writeRAM(cmd, row) }

// WriteRows sends the first n rows into one RAM after cmd.
func (d *SSD1683) WriteRows(cmd byte, n int, row func(y int, dst []byte)) { d.writeRows(cmd, n, row) }

// WriteTables sends the five 42-byte tables on 0x20–0x24.
func (d *SSD1683) WriteTables(tables *[5][42]byte) { d.writeTables(tables) }

// SendSetup sends the panel, power, booster, clock, resolution, VCOM, TCON and
// power-saving settings with the given VCOM and data interval.
func (d *SSD1683) SendSetup(vcomInterval byte) { d.setup(vcomInterval) }

// FastStep is one fast update on a powered controller (no reset, setup or power
// cycle): both planes over the whole glass, partial mode on over FastPTL, the
// given tables, refresh, partial mode off. It returns the refresh's BUSY low
// time in ms.
func (d *SSD1683) FastStep(old, new func(y int, dst []byte), tables *[5][42]byte) (refreshLowMs int, err error) {
	return d.fastStep(old, new, tables)
}

// PowerUp powers the controller up from off as every update does (lines, power,
// reset pulse, restore), sampling the rail's level before and after power when
// sampleRail is set.
func (b Boot) PowerUp(sampleRail bool) (railOff, railOn bool) { return b.powerUp(sampleRail) }

// PulseReset raises CS and pulses RES high, low, high, 10 ms each, through the
// device's Delay.
func (d *SSD1683) PulseReset() { d.pulseReset() }

// AppendUint appends v in decimal, AppendLevel '1' for high and '0' for low,
// and AppendMs a duration in whole milliseconds, or -1 for a negative one: the
// formats of the driver's answer lines, for the packages that print their own.
func AppendUint(dst []byte, v uint) []byte { return appendUint(dst, v) }

// AppendLevel is described at AppendUint.
func AppendLevel(dst []byte, high bool) []byte { return appendLevel(dst, high) }

// AppendMs is described at AppendUint.
func AppendMs(dst []byte, d time.Duration) []byte { return appendMs(dst, d) }

// appendMs appends d in whole milliseconds, or -1 for a negative d.
func appendMs(dst []byte, d time.Duration) []byte {
	if d < 0 {
		return append(dst, "-1"...)
	}
	return appendUint(dst, uint(d/time.Millisecond))
}
