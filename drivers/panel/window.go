package panel

import (
	"image/color"

	"github.com/itohio/tinygui/examples/framebuffer"
)

// The window `pattern window` updates: x 160–239 (frame bytes 20–29) and
// y 80–119.
const (
	windowX       = 160
	windowY       = 80
	windowW       = 80
	windowH       = 40
	windowBytes   = windowW / 8 * windowH
	windowByteCol = windowX / 8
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
// 160,80 with a black 80×8 band at y 96) and packs it for the panel: 10 bytes
// per row, MSB the leftmost pixel, bit 1 white, bit 0 black. A pixel is white
// only when it holds tinygui's white.
func WindowImage() *[windowBytes]byte {
	windowBand.SetY0(windowY)
	_ = windowBand.FillRectangle(windowX, windowY, windowW, windowH, white)
	_ = windowBand.FillRectangle(windowX, 96, windowW, 8, black)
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
// with the last WindowImage at frame bytes 20–29 of rows 80–119.
func windowRow(y int, dst []byte) {
	whiteRow(y, dst)
	if r := y - windowY; r >= 0 && r < windowH {
		copy(dst[windowByteCol:], windowImg[r*windowW/8:(r+1)*windowW/8])
	}
}

// Partial-mode commands of the UC81xx command set: enter partial mode, set the
// partial window, leave partial mode.
const (
	cmdPartialWindow = 0x90
	cmdPartialIn     = 0x91
	cmdPartialOut    = 0x92
)

// windowPTL is the 0x90 window: x 160 to 239 (the start's low 3 bits zero,
// the end's set), y 80 to 119, then 01 (scan inside and outside the window).
var windowPTL = [9]byte{
	windowX >> 8, windowX & 0xF8,
	(windowX + windowW - 1) >> 8, (windowX+windowW-1)&0xFF | 0x07,
	windowY >> 8, windowY & 0xFF,
	(windowY + windowH - 1) >> 8, (windowY + windowH - 1) & 0xFF,
	0x01,
}

// Window runs the fast window update on a controller that has just been
// reset. After a power-up both planes hold whatever the RAM came up with, so
// it writes both over the whole glass first: an all-white old plane and the
// white page with the window as the new plane. Then it turns partial mode on
// for the window, sends the five DU tables, starts the auto sequence (power
// on, refresh, power off), waits up to 15 s for BUSY to go low and back high,
// and turns partial mode off. It sends no deep sleep and no full update. It
// returns how many 1 ms samples BUSY read low after the auto sequence
// started; a refresh that never pulls BUSY low is ErrBusy.
func (d *SSD1683) Window() (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	WindowImage()
	d.setup(vcomIntervalPartial)
	d.writeRAM(cmdDataOld, whiteRow)
	d.writeRAM(cmdDataNew, windowRow)
	d.command(cmdPartialIn)
	d.command(cmdPartialWindow)
	d.data(windowPTL[:])
	d.writeTables(&duTables)
	d.command(cmdAutoSequence, checkA5)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdPartialOut)
	return refreshLowMs, err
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
