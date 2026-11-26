package bringup

import "github.com/itohio/EasyRobot/drivers/panel"

// Window commands the vendor's partial refresh sends before the data.
const (
	cmdRAMXRange   = 0x44
	cmdRAMYRange   = 0x45
	cmdRAMXCounter = 0x4E
	cmdRAMYCounter = 0x4F
)

// partialRows is the height of the region a partial update writes: the top
// 40 rows.
const partialRows = 40

// fullEvery is the call on which `pattern partial` runs the full update
// instead and the partial count returns to 0.
const fullEvery = 5

// duTables are the vendor's DU partial-update tables for 0x20–0x24 (VCOM, WW,
// BW, WB, BB), 42 bytes each.
var duTables = [5][42]byte{
	{0x01, 0x14, 0x00, 0x00, 0x00, 0x01},
	{0x01, 0x14, 0x00, 0x00, 0x00, 0x01},
	{0x01, 0x94, 0x00, 0x00, 0x00, 0x01},
	{0x01, 0x54, 0x00, 0x00, 0x00, 0x01},
	{0x01, 0x14, 0x00, 0x00, 0x00, 0x01},
}

// PartialTop updates the top 40 rows with the vendor's partial update on a
// controller that has just been reset: it waits up to 1 s for BUSY high,
// sends the setup (VCOM interval D7), the top-40-rows window, 2000 white bytes
// on 0x13 and the five DU tables, starts the auto sequence and waits up to
// 15 s for BUSY to go low and back high. It sends no deep sleep. It returns
// how many 1 ms samples BUSY read low after the auto sequence started; a
// refresh that never pulls BUSY low is panel.ErrBusy.
func PartialTopD(d *panel.SSD1683) (refreshLowMs int, err error) {
	if err := d.WaitHigh(panel.ResetTimeoutMs); err != nil {
		return 0, err
	}
	d.SendSetup(panel.VCOMIntervalPartial)
	partialAddress(d, 0, panel.RowBytes-1, 0, partialRows-1)
	d.WriteRows(panel.CmdDataNew, partialRows, panel.WhiteRow)
	return partialRefresh(d)
}

// partialAddress sends the vendor's window for the partial update: frame
// bytes xb0–xb1 (8 pixels each) and rows y0–y1, inclusive, with the RAM
// counters at the window's top left.
func partialAddress(d *panel.SSD1683, xb0, xb1 byte, y0, y1 int) {
	d.SendCommand(cmdRAMXRange, xb0, xb1)
	d.SendCommand(cmdRAMYRange, byte(y0), byte(y0>>8), byte(y1), byte(y1>>8))
	d.SendCommand(cmdRAMXCounter, xb0)
	d.SendCommand(cmdRAMYCounter, byte(y0), byte(y0>>8))
}

// partialRefresh sends the five DU tables, starts the auto sequence and waits
// up to 15 s for BUSY to go low and back high. It sends no deep sleep.
func partialRefresh(d *panel.SSD1683) (refreshLowMs int, err error) {
	d.WriteTables(&duTables)
	d.SendCommand(panel.CmdAutoSequence, panel.CheckA5)
	return d.WaitPulse(panel.RefreshTimeoutMs)
}

// PartialTop powers the panel up from off as FullFrame does and runs the
// partial update of the top 40 rows through d.
func PartialTop(b panel.Boot, d *panel.SSD1683) (refreshLowMs int, err error) {
	b.PowerUp(false)
	b.Restore()
	return PartialTopD(d)
}

// PartialCounter counts the `ok` partial updates since the last `ok` full one.
type PartialCounter struct {
	count int
}

// PartialResult is one `pattern partial` call.
type PartialResult struct {
	Full  bool // the call ran the full update
	LowMs int  // BUSY low after the auto sequence, in 1 ms samples
	Count int  // partial updates since the last full one, after this call
	Err   error
}

// Pattern runs one `pattern partial` call: calls 1 to 4 since the last full
// update are the partial update of the top rows; once 4 or more partial
// updates (windows included) have run, the call is the full update of row
// (the `pattern full` body). An ok partial adds one to the count and an ok
// full update sets it to 0; a call that fails leaves it unchanged.
func (c *PartialCounter) Pattern(b panel.Boot, d *panel.SSD1683, row func(y int, dst []byte)) PartialResult {
	if c.count+1 >= fullEvery {
		lowMs, err := c.Full(b, d, row)
		return PartialResult{Full: true, LowMs: lowMs, Count: c.count, Err: err}
	}
	lowMs, err := PartialTop(b, d)
	if err == nil {
		c.count++
	}
	return PartialResult{LowMs: lowMs, Count: c.count, Err: err}
}

// Full runs the full update of row (the `pattern full` body); when it succeeds
// the count returns to 0, when it fails the count is unchanged.
func (c *PartialCounter) Full(b panel.Boot, d *panel.SSD1683, row func(y int, dst []byte)) (refreshLowMs int, err error) {
	refreshLowMs, err = b.FullFrame(d, row)
	if err == nil {
		c.count = 0
	}
	return refreshLowMs, err
}

// AppendPartial appends the `pattern partial` answer line, newline included:
// "ok partial low_ms=<n> count=<k>", "ok full low_ms=<n> count=0" on the
// fifth call, or "err busy low_ms=<n> count=<k>".
func AppendPartial(dst []byte, r PartialResult) []byte {
	switch {
	case r.Err != nil:
		dst = append(dst, "err busy low_ms="...)
	case r.Full:
		dst = append(dst, "ok full low_ms="...)
	default:
		dst = append(dst, "ok partial low_ms="...)
	}
	dst = appendUint(dst, uint(r.LowMs))
	dst = append(dst, " count="...)
	dst = appendUint(dst, uint(r.Count))
	return append(dst, '\n')
}

// appendUint appends v in decimal (a copy of the driver package's: the answer
// lines of the probes use it, and the two packages share no unexported names).
func appendUint(dst []byte, v uint) []byte {
	var digits [20]byte
	i := len(digits)
	for {
		i--
		digits[i] = byte('0' + v%10)
		v /= 10
		if v == 0 {
			break
		}
	}
	return append(dst, digits[i:]...)
}
