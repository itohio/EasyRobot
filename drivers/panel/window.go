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

// Window runs the window's update on a controller that has just been reset.
// The power-up leaves the controller's old and new planes holding whatever the
// RAM came up with, and a partial update drives the whole glass from them, so
// it first lays a clean base: after waiting up to 1 s for BUSY high it runs an
// all-white full update over both planes (GC tables, auto sequence, no deep
// sleep, about 1.2 s). Then, in the same power session, it sends the partial
// setup, the window address, the 400 image bytes on 0x13 and the five DU
// tables, starts the auto sequence and waits up to 15 s for BUSY to go low and
// back high. It sends no deep sleep. It returns how many 1 ms samples BUSY
// read low after the window's auto sequence started; a base or a window
// refresh that never pulls BUSY low is ErrBusy, and a failed base sends no
// window.
func (d *SSD1683) Window() (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	if _, err := d.cleanBase(); err != nil {
		return 0, err
	}
	d.setup(vcomIntervalPartial)
	d.partialAddress(windowByteCol, windowByteCol+windowW/8-1, windowY, windowY+windowH-1)
	d.command(cmdDataNew)
	d.data(WindowImage()[:])
	return d.partialRefresh()
}

// cleanBase runs an all-white full update over both planes and leaves the
// controller awake (no deep sleep), so the RAM and the glass agree before a
// partial update.
func (d *SSD1683) cleanBase() (refreshLowMs int, err error) {
	d.setup(vcomIntervalFull)
	d.writeRAM(cmdDataOld, whiteRow)
	d.writeRAM(cmdDataNew, whiteRow)
	d.writeTables(&gcTables)
	d.command(cmdAutoSequence, checkA5)
	return d.waitPulse(refreshTimeoutMs)
}

// Window runs one `pattern window` call: the panel powers up from off as for
// the other updates, then the clean base and the window's partial update run.
// The base is a full update, so an ok window leaves the partial count at 1:
// the window itself. A failed call leaves the count unchanged.
func (c *PartialCounter) Window(b Boot, d *SSD1683) PartialResult {
	b.powerUp(false)
	b.Restore()
	lowMs, err := d.Window()
	if err == nil {
		c.count = 1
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
