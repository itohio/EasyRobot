// Package bringup holds the bring-up experiments and measurements of the
// CrowPanel 4.2" glass: the early partial-window updates, the BUSY and power-on
// probes and the pad and rail readings, each with its serial answer line. They
// run on the panel driver's exported seam and are used by the bring-up firmware;
// the demo does not need them.
package bringup

import (
	"image/color"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/tinygui/examples/framebuffer"
)

// The window `pattern window` draws: x 40–119 (frame bytes 5–14) and
// y 184–223, with the black bar at y 200–207.
const (
	windowX       = 40
	windowY       = 184
	windowW       = 80
	windowH       = 40
	windowBarY    = 200
	windowBarH    = 8
	windowBytes   = windowW / 8 * windowH
	windowByteCol = windowX / 8
)

// The bar the window before this one left on the glass (at 048f8753):
// x 160–239, y 96–103. The fast window whitens it.
const (
	lastBarX = 160
	lastBarY = 96
)

var (
	white = color.RGBA{R: 255, G: 255, B: 255, A: 255}
	black = color.RGBA{R: 0, G: 0, B: 0, A: 255}
)

// windowBand is the 400×40 band that holds the window's rows, drawn by
// tinygui's framebuffer. It is set up once.
var (
	windowPix  [uc8179.Width * windowH]uint16
	windowBand = framebuffer.NewBand(uc8179.Width, uc8179.Height, windowH, windowPix[:], nil)
	windowImg  [windowBytes]byte
)

// WindowImage draws the window with tinygui's framebuffer (white 80×40 at
// 40,184 with a black 80×8 bar at y 200) and packs it for the panel: 10 bytes
// per row, MSB the leftmost pixel, bit 1 white, bit 0 black. A pixel is white
// only when it holds tinygui's white.
func WindowImage() *[windowBytes]byte {
	windowBand.SetY0(windowY)
	_ = windowBand.FillRectangle(windowX, windowY, windowW, windowH, white)
	_ = windowBand.FillRectangle(windowX, windowBarY, windowW, windowBarH, black)
	whitePix := framebuffer.To565(white)
	for row := range windowH {
		line := windowPix[row*uc8179.Width+windowX : row*uc8179.Width+windowX+windowW]
		for i := range windowW / 8 {
			var b byte
			for bit, p := range line[i*8 : i*8+8] {
				if p == whitePix {
					b |= 0x80 >> bit
				}
			}
			windowImg[row*windowW/8+i] = b
		}
	}
	return &windowImg
}

// windowRow fills row y of the glass `pattern window` leaves: a white page
// with the last WindowImage at frame bytes 5–14 of rows 184–223.
func windowRow(y int, dst []byte) {
	uc8179.WhiteRow(y, dst)
	if r := y - windowY; r >= 0 && r < windowH {
		copy(dst[windowByteCol:], windowImg[r*windowW/8:(r+1)*windowW/8])
	}
}

// lastWindowRow fills row y of the glass the window before this one left: a
// white page with the black bar at x 160–239, y 96–103.
func lastWindowRow(y int, dst []byte) {
	uc8179.WhiteRow(y, dst)
	if y >= lastBarY && y < lastBarY+windowBarH {
		clear(dst[lastBarX/8 : (lastBarX+windowW)/8])
	}
}

// The partial window holds both bars: x 40–239, y 96–223.
const (
	ptlX0 = windowX
	ptlX1 = lastBarX + windowW - 1
	ptlY0 = lastBarY
	ptlY1 = windowY + windowH - 1
)

// windowPTL is the 0x90 window (the start's low 3 bits zero, the end's set),
// then 01 (scan inside and outside the window).
var windowPTL = [9]byte{
	ptlX0 >> 8, ptlX0 & 0xF8,
	ptlX1 >> 8, ptlX1&0xFF | 0x07,
	ptlY0 >> 8, ptlY0 & 0xFF,
	ptlY1 >> 8, ptlY1 & 0xFF,
	0x01,
}

// Window runs the fast window update on a controller that has just been
// reset: it moves the bar from where the last window left it to the new
// window. After a power-up both planes hold whatever the RAM came up with, so
// it writes both over the whole glass first: the old plane as the glass the
// last window left (white page, bar at x 160–239, y 96–103) and the new plane
// as the white page with the new window. Then it turns partial mode on for
// the box that holds both bars, sends the five DU tables, starts the auto
// sequence (power on, refresh, power off), waits up to 15 s for BUSY to go
// low and back high, and turns partial mode off. It sends no deep sleep and
// no full update. It returns how many 1 ms samples BUSY read low after the
// auto sequence started; a refresh that never pulls BUSY low is uc8179.ErrBusy.
func Window(d *uc8179.Device) (refreshLowMs int, err error) {
	WindowImage()
	return fastMove(d, lastWindowRow, windowRow, &windowPTL)
}

// fastMove is the fast partial update on a controller that has just been
// reset: the partial setup, the old and new planes over the whole glass, then
// partial mode on for the window ptl, the DU tables, the auto sequence, the
// wait for the low pulse, and partial mode off. No deep sleep, no full update.
func fastMove(d *uc8179.Device, oldRow, newRow func(y int, dst []byte), ptl *[9]byte) (refreshLowMs int, err error) {
	if err := d.WaitHigh(uc8179.ResetTimeoutMs); err != nil {
		return 0, err
	}
	d.SendSetup(uc8179.VCOMIntervalPartial)
	d.WriteRAM(uc8179.CmdDataOld, oldRow)
	d.WriteRAM(uc8179.CmdDataNew, newRow)
	d.SendCommand(uc8179.CmdPartialIn)
	d.SendCommand(uc8179.CmdPartialWindow)
	d.SendData(ptl[:])
	d.WriteTables(&duTables)
	d.SendCommand(uc8179.CmdAutoSequence, uc8179.CheckA5)
	refreshLowMs, err = d.WaitPulse(uc8179.RefreshTimeoutMs)
	d.SendCommand(uc8179.CmdPartialOut)
	return refreshLowMs, err
}

// maxBandH is the tallest band a fast update redraws: the 24-row path mark.
const maxBandH = 24

// band is h packed glass rows from y (50 bytes each, MSB the leftmost pixel,
// bit 1 white), drawn with tinygui's framebuffer: white with black
// rectangles. Every other row of its plane is white.
type band struct {
	y, h int16
	img  [maxBandH * uc8179.RowBytes]byte
}

// The old and new planes of the next fast update.
var oldBand, newBand band

// begin starts the band at rows y..y+h-1, all white.
func (b *band) begin(y, h int16) {
	b.y, b.h = y, h
	windowBand.SetY0(y)
	_ = windowBand.FillRectangle(0, y, uc8179.Width, h, white)
}

// rect draws a black w-wide rectangle over the band's rows at x.
func (b *band) rect(x, w int16) {
	_ = windowBand.FillRectangle(x, b.y, w, b.h, black)
}

// pack packs the band's rows into img.
func (b *band) pack() {
	whitePix := framebuffer.To565(white)
	for row := range int(b.h) {
		line := windowPix[row*uc8179.Width : (row+1)*uc8179.Width]
		for i := range uc8179.RowBytes {
			var v byte
			for bit, p := range line[i*8 : i*8+8] {
				if p == whitePix {
					v |= 0x80 >> bit
				}
			}
			b.img[row*uc8179.RowBytes+i] = v
		}
	}
}

// row fills glass row y: the band's row, or white outside it.
func (b *band) row(y int, dst []byte) {
	if r := y - int(b.y); r >= 0 && r < int(b.h) {
		copy(dst, b.img[r*uc8179.RowBytes:(r+1)*uc8179.RowBytes])
		return
	}
	uc8179.WhiteRow(y, dst)
}

func oldBandRow(y int, dst []byte) { oldBand.row(y, dst) }
func newBandRow(y int, dst []byte) { newBand.row(y, dst) }

// fastBands runs one fast update from oldBand to newBand over fastPTL: the
// panel powers up from off as for the other updates, then fastMove. An ok
// update adds one to the partial count; a failed one leaves it.
func fastBands(c *PartialCounter, b uc8179.Boot, d *uc8179.Device) PartialResult {
	b.PowerUp(false)
	b.Restore()
	lowMs, err := fastMove(d, oldBandRow, newBandRow, uc8179.FastPTL())
	if err == nil {
		c.count++
	}
	return PartialResult{LowMs: lowMs, Count: c.count, Err: err}
}

// slower keeps the slower of two ok results, with the later count.
func slower(s, r PartialResult) PartialResult {
	if r.LowMs >= s.LowMs {
		s = r
	}
	s.Count = r.Count
	return s
}

// marchXs are the bar positions `pattern march` steps through, in order, all
// FillRectangle(x, 200, 80, 8); after the last it returns to the first. They
// do not overlap.
var marchXs = [...]int16{40, 160, 280}

// March is `pattern march`: it steps the bar through marchXs. The zero March
// has the bar at x 40, where `pattern window` leaves it.
type March struct {
	at int // index in marchXs of the bar on the glass
}

// Step runs one step: one fast update clears the bar at marchXs[at] and draws
// the next one, with the partial window over the box that holds both bars
// (y 200–207). An ok step moves at on; a failed one leaves it.
func (m *March) Step(c *PartialCounter, b uc8179.Boot, d *uc8179.Device) PartialResult {
	next := (m.at + 1) % len(marchXs)
	from, to := marchXs[m.at], marchXs[next]
	oldBand.begin(windowBarY, windowBarH)
	oldBand.rect(from, windowW)
	oldBand.pack()
	newBand.begin(windowBarY, windowBarH)
	newBand.rect(to, windowW)
	newBand.pack()
	uc8179.SetPTL(min(from, to), max(from, to)+windowW-1, windowBarY, windowBarY+windowBarH-1)
	r := fastBands(c, b, d)
	if r.Err == nil {
		m.at = next
	}
	return r
}

// Cycle runs one cycle of steps, one per position, and returns the slowest
// step's low time and the count after it. It stops at a failed step and
// returns that step's result.
func (m *March) Cycle(c *PartialCounter, b uc8179.Boot, d *uc8179.Device) PartialResult {
	var s PartialResult
	for range marchXs {
		r := m.Step(c, b, d)
		if r.Err != nil {
			return r
		}
		s = slower(s, r)
	}
	return s
}

// AppendMarch appends the `pattern march` answer line, newline included:
// "ok march low_ms=<slowest> count=<k>" or "err busy low_ms=<n> count=<k>".
func AppendMarch(dst []byte, r PartialResult) []byte {
	return appendFastAnswer(dst, "ok march low_ms=", r)
}

// The `pattern path` mark is FillRectangle(x, y, 40, 24). Its position stays
// in x 40–320 and y 40–240, starts at (40, 40) and moves 1 across and 1 down
// per step.
const (
	pathW, pathH   = 40, 24
	pathX0, pathX1 = 40, 320
	pathY0, pathY1 = 40, 240
	pathDX, pathDY = 1, 1
)

// pathSteps is how many steps follow the opening clear before the answer.
const pathSteps = 4

// cmdPowerOff turns the controller's panel supplies off (the auto sequence's
// last part); the path sends it when it stops.
const cmdPowerOff = 0x02

// pathNext is the mark's next position and direction: an axis whose next
// step would leave its range reverses first.
func pathNext(x, y, dx, dy int16) (nx, ny, ndx, ndy int16) {
	if x+dx < pathX0 || x+dx > pathX1 {
		dx = -dx
	}
	if y+dy < pathY0 || y+dy > pathY1 {
		dy = -dy
	}
	return x + dx, y + dy, dx, dy
}

// Path is `pattern path`: one mark that slides in small steps across and
// down, with the controller kept powered between steps.
type Path struct {
	powered      bool // the opening clear ran and the supplies are on; the mark is at x, y
	x, y, dx, dy int16
}

// invertedNewRow is newBandRow with every pixel flipped.
func invertedNewRow(y int, dst []byte) {
	newBand.row(y, dst)
	for i := range dst {
		dst[i] = ^dst[i]
	}
}

// Open is the opening clear. What the glass shows is unknown, so the panel
// powers up from off as for the other updates, and one DU refresh over the
// whole glass drives every pixel to the white page with the mark at (40, 40):
// the old plane is that page inverted. It uses the vendor DU tables, turns
// the supplies on (04), refreshes (12) and leaves them on for the steps. An
// ok clear sets the partial count to 0.
func (p *Path) Open(c *PartialCounter, b uc8179.Boot, d *uc8179.Device) PartialResult {
	p.powered = false
	newBand.begin(pathY0, pathH)
	newBand.rect(pathX0, pathW)
	newBand.pack()
	uc8179.SetPTL(0, uc8179.Width-1, 0, uc8179.Height-1)
	b.PowerUp(false)
	b.Restore()
	lowMs, err := openSlide(d)
	if err == nil {
		c.count = 0
		*p = Path{powered: true, x: pathX0, y: pathY0, dx: pathDX, dy: pathDY}
	}
	return PartialResult{LowMs: lowMs, Count: c.count, Err: err}
}

// openSlide sends the opening clear on a controller that has just been reset.
func openSlide(d *uc8179.Device) (refreshLowMs int, err error) {
	if err := d.WaitHigh(uc8179.ResetTimeoutMs); err != nil {
		return 0, err
	}
	d.SendSetup(uc8179.VCOMIntervalPartial)
	d.WriteRAM(uc8179.CmdDataOld, invertedNewRow)
	d.WriteRAM(uc8179.CmdDataNew, newBandRow)
	d.SendCommand(uc8179.CmdPartialIn)
	d.SendCommand(uc8179.CmdPartialWindow)
	d.SendData(uc8179.FastPTL()[:])
	d.WriteTables(&duTables)
	d.SendCommand(uc8179.CmdPowerOn)
	if _, err := d.WaitPulse(uc8179.ResetTimeoutMs); err != nil {
		return 0, err
	}
	d.SendCommand(uc8179.CmdRefresh)
	refreshLowMs, err = d.WaitPulse(uc8179.RefreshTimeoutMs)
	d.SendCommand(uc8179.CmdPartialOut)
	return refreshLowMs, err
}

// Step is one step on the powered controller: no reset, no setup, no power
// on or off. It writes the old plane with the mark it clears and the new
// plane with the mark at pathNext, turns partial mode on over the whole glass
// (x 0–399, y 0–299), sends the step DU tables (pathDUTables), refreshes (12)
// and turns partial mode off. An ok step adds one to the count and moves the mark; a failed one
// leaves both.
func (p *Path) Step(c *PartialCounter, d *uc8179.Device) PartialResult {
	nx, ny, ndx, ndy := pathNext(p.x, p.y, p.dx, p.dy)
	oldBand.begin(p.y, pathH)
	oldBand.rect(p.x, pathW)
	oldBand.pack()
	newBand.begin(ny, pathH)
	newBand.rect(nx, pathW)
	newBand.pack()
	uc8179.SetPTL(0, uc8179.Width-1, 0, uc8179.Height-1)
	lowMs, err := slideOneStep(d)
	if err == nil {
		c.count++
		p.x, p.y, p.dx, p.dy = nx, ny, ndx, ndy
	}
	return PartialResult{LowMs: lowMs, Count: c.count, Err: err}
}

// slideOneStep sends one step on the powered controller.
func slideOneStep(d *uc8179.Device) (refreshLowMs int, err error) {
	return d.FastStep(oldBandRow, newBandRow, uc8179.PathDUTables())
}

// Stop turns the supplies off (02) if the path left them on, and waits for
// it. Call it before anything else drives the panel.
func (p *Path) Stop(d *uc8179.Device) {
	if !p.powered {
		return
	}
	p.powered = false
	d.SendCommand(cmdPowerOff)
	_, _ = d.WaitPulse(uc8179.ResetTimeoutMs)
}

// Run is one `pattern path` call: the opening clear and pathSteps steps. It
// returns the slowest step's low time (not the opening's) and the count after
// the last; it stops at a failed update and returns that update's result.
func (p *Path) Run(c *PartialCounter, b uc8179.Boot, d *uc8179.Device) PartialResult {
	if r := p.Open(c, b, d); r.Err != nil {
		return r
	}
	var s PartialResult
	for range pathSteps {
		r := p.Step(c, d)
		if r.Err != nil {
			return r
		}
		s = slower(s, r)
	}
	return s
}

// AppendPath appends the `pattern path` answer line, newline included:
// "ok path low_ms=<slowest> count=<k>" or "err busy low_ms=<n> count=<k>".
func AppendPath(dst []byte, r PartialResult) []byte {
	return appendFastAnswer(dst, "ok path low_ms=", r)
}

// appendFastAnswer appends ok (or "err busy low_ms=" on an error), the low
// time, " count=" and the count, and a newline.
func appendFastAnswer(dst []byte, ok string, r PartialResult) []byte {
	if r.Err != nil {
		dst = append(dst, "err busy low_ms="...)
	} else {
		dst = append(dst, ok...)
	}
	dst = appendUint(dst, uint(r.LowMs))
	dst = append(dst, " count="...)
	dst = appendUint(dst, uint(r.Count))
	return append(dst, '\n')
}

// Window runs one `pattern window` call: the panel powers up from off as for
// the other updates, then the fast window runs. It is a partial update, so an
// ok window adds one to the partial count; a failed one leaves it.
func (c *PartialCounter) Window(b uc8179.Boot, d *uc8179.Device) PartialResult {
	b.PowerUp(false)
	b.Restore()
	lowMs, err := Window(d)
	if err == nil {
		c.count++
	}
	return PartialResult{LowMs: lowMs, Count: c.count, Err: err}
}

// AppendWindow appends the `pattern window` answer line, newline included:
// "ok window low_ms=<n> count=<k>" or "err busy low_ms=<n> count=<k>".
func AppendWindow(dst []byte, r PartialResult) []byte {
	if r.Err != nil {
		dst = append(dst, "err busy low_ms="...)
	} else {
		dst = append(dst, "ok window low_ms="...)
	}
	dst = appendUint(dst, uint(r.LowMs))
	dst = append(dst, " count="...)
	dst = appendUint(dst, uint(r.Count))
	return append(dst, '\n')
}
