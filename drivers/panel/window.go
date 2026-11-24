package panel

import (
	"image/color"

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
	windowPix  [Width * windowH]uint16
	windowBand = framebuffer.NewBand(Width, Height, windowH, windowPix[:], nil)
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
		line := windowPix[row*Width+windowX : row*Width+windowX+windowW]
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
	whiteRow(y, dst)
	if r := y - windowY; r >= 0 && r < windowH {
		copy(dst[windowByteCol:], windowImg[r*windowW/8:(r+1)*windowW/8])
	}
}

// lastWindowRow fills row y of the glass the window before this one left: a
// white page with the black bar at x 160–239, y 96–103.
func lastWindowRow(y int, dst []byte) {
	whiteRow(y, dst)
	if y >= lastBarY && y < lastBarY+windowBarH {
		clear(dst[lastBarX/8 : (lastBarX+windowW)/8])
	}
}

// Partial-mode commands of the UC81xx command set: enter partial mode, set the
// partial window, leave partial mode.
const (
	cmdPartialWindow = 0x90
	cmdPartialIn     = 0x91
	cmdPartialOut    = 0x92
)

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
// auto sequence started; a refresh that never pulls BUSY low is ErrBusy.
func (d *SSD1683) Window() (refreshLowMs int, err error) {
	WindowImage()
	return d.fastMove(lastWindowRow, windowRow, &windowPTL)
}

// fastMove is the fast partial update on a controller that has just been
// reset: the partial setup, the old and new planes over the whole glass, then
// partial mode on for the window ptl, the DU tables, the auto sequence, the
// wait for the low pulse, and partial mode off. No deep sleep, no full update.
func (d *SSD1683) fastMove(oldRow, newRow func(y int, dst []byte), ptl *[9]byte) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.setup(vcomIntervalPartial)
	d.writeRAM(cmdDataOld, oldRow)
	d.writeRAM(cmdDataNew, newRow)
	d.command(cmdPartialIn)
	d.command(cmdPartialWindow)
	d.data(ptl[:])
	d.writeTables(&duTables)
	d.command(cmdAutoSequence, checkA5)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdPartialOut)
	return refreshLowMs, err
}

// marchXs are the bar positions `pattern march` steps through, in order, all
// FillRectangle(x, 200, 80, 8); after the last it returns to the first. They
// do not overlap.
var marchXs = [...]int16{40, 160, 280}

// The packed bar band rows (y 200–207, 50 bytes each) of the bar a step
// clears and the bar it draws, and the step's partial window.
var (
	marchOld [windowBarH * RowBytes]byte
	marchNew [windowBarH * RowBytes]byte
	marchPTL [9]byte
)

// drawMarchBar draws the band y 200–207 with tinygui's framebuffer, white with
// the black bar FillRectangle(x, 200, 80, 8), and packs it into dst: 50 bytes
// per row, MSB the leftmost pixel, bit 1 white.
func drawMarchBar(x int16, dst *[windowBarH * RowBytes]byte) {
	windowBand.SetY0(windowBarY)
	_ = windowBand.FillRectangle(0, windowBarY, Width, windowBarH, white)
	_ = windowBand.FillRectangle(x, windowBarY, windowW, windowBarH, black)
	whitePix := framebuffer.To565(white)
	for row := range windowBarH {
		line := windowPix[row*Width : (row+1)*Width]
		for i := range RowBytes {
			var b byte
			for bit, p := range line[i*8 : i*8+8] {
				if p == whitePix {
					b |= 0x80 >> bit
				}
			}
			dst[row*RowBytes+i] = b
		}
	}
}

// marchOldRow and marchNewRow fill row y of the glass before and after a step:
// a white page with the packed bar band at rows 200–207.
func marchOldRow(y int, dst []byte) { marchRow(y, dst, &marchOld) }
func marchNewRow(y int, dst []byte) { marchRow(y, dst, &marchNew) }

func marchRow(y int, dst []byte, band *[windowBarH * RowBytes]byte) {
	if r := y - windowBarY; r >= 0 && r < windowBarH {
		copy(dst, band[r*RowBytes:(r+1)*RowBytes])
		return
	}
	whiteRow(y, dst)
}

// March is `pattern march`: it steps the bar through marchXs. The zero March
// has the bar at x 40, where `pattern window` leaves it.
type March struct {
	at int // index in marchXs of the bar on the glass
}

// Step runs one step: the panel powers up from off as for the other updates,
// then one fast partial clears the bar at marchXs[at] and draws the next one,
// with the partial window over the box that holds both bars (y 200–207). An
// ok step adds one to the partial count and moves at on; a failed one leaves
// both.
func (m *March) Step(c *PartialCounter, b Boot, d *SSD1683) PartialResult {
	next := (m.at + 1) % len(marchXs)
	from, to := marchXs[m.at], marchXs[next]
	drawMarchBar(from, &marchOld)
	drawMarchBar(to, &marchNew)
	x0, x1 := min(from, to), max(from, to)+windowW-1
	marchPTL = [9]byte{
		byte(x0 >> 8), byte(x0) & 0xF8,
		byte(x1 >> 8), byte(x1) | 0x07,
		windowBarY >> 8, windowBarY & 0xFF,
		(windowBarY + windowBarH - 1) >> 8, (windowBarY + windowBarH - 1) & 0xFF,
		0x01,
	}
	b.powerUp(false)
	b.Restore()
	lowMs, err := d.fastMove(marchOldRow, marchNewRow, &marchPTL)
	if err == nil {
		c.count++
		m.at = next
	}
	return PartialResult{LowMs: lowMs, Count: c.count, Err: err}
}

// Cycle runs one cycle of steps, one per position, and returns the slowest
// step's low time and the count after it. It stops at a failed step and
// returns that step's result.
func (m *March) Cycle(c *PartialCounter, b Boot, d *SSD1683) PartialResult {
	var slowest PartialResult
	for range marchXs {
		r := m.Step(c, b, d)
		if r.Err != nil {
			return r
		}
		if r.LowMs >= slowest.LowMs {
			slowest = r
		}
		slowest.Count = r.Count
	}
	return slowest
}

// AppendMarch appends the `pattern march` answer line, newline included:
// "ok march low_ms=<slowest> count=<k>" or "err busy low_ms=<n> count=<k>".
func AppendMarch(dst []byte, r PartialResult) []byte {
	if r.Err != nil {
		dst = append(dst, "err busy low_ms="...)
	} else {
		dst = append(dst, "ok march low_ms="...)
	}
	dst = appendUint(dst, uint(r.LowMs))
	dst = append(dst, " count="...)
	dst = appendUint(dst, uint(r.Count))
	return append(dst, '\n')
}

// Window runs one `pattern window` call: the panel powers up from off as for
// the other updates, then the fast window runs. It is a partial update, so an
// ok window adds one to the partial count; a failed one leaves it.
func (c *PartialCounter) Window(b Boot, d *SSD1683) PartialResult {
	b.powerUp(false)
	b.Restore()
	lowMs, err := d.Window()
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
