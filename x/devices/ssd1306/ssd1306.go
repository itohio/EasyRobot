// Package ssd1306 drives a 128x64 SSD1306 OLED on I2C. It has no drawing of its own: a program paints with tinygui (fb.Canvas, package draw,
// text) through Paint, in one of two ways that differ only in memory.
//
//   - New holds no frame. Paint draws the screen one page at a time into a single 141-byte transfer buffer that is the page's whole
//     I2C transaction (the window commands, a control byte, then 128 columns), so a device short of RAM pays 141 bytes, not 1024, and draw
//     runs once per page.
//   - NewWithBuffer is given the frame (a 128x64 fb.Pages fb.Mono, static or allocated once by the caller). Paint clears it, draws into it once
//     and sends its 8 pages, so draw runs once.
//
// Neither allocates after construction. For a program, like the I2S audio tests, that must show that it makes no heap allocation after
// start-up, the frame and the page buffer are the only memory the display needs.
package ssd1306

import (
	"fmt"
	"unsafe"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/tinygui/fb"
)

const (
	// Width and Height are the display's size in pixels.
	Width  = 128
	Height = 64
	// Address is the usual 7-bit I2C address (0x3D when the module's SA0 pad is high).
	Address = 0x3C

	pages   = Height / 8
	dataCtl = 0x40 // control byte: the bytes that follow are display data
	cmdCtl  = 0x00 // control byte: the bytes that follow are commands
	coCmd   = 0x80 // control byte, Co=1: the one byte that follows is a command, then comes another control byte (datasheet 8.1.5.1, figure 8-7)

	// A page is one transaction: the window (0x21 first, last column; 0x22 first, last page) as six command bytes each behind coCmd, then dataCtl
	// and the 128 columns.
	winLen  = 2 * 6
	pageLen = winLen + 1 + Width // 141
)

// Device is one display. The zero value is not usable: use New or NewWithBuffer.
type Device struct {
	bus     devices.I2C
	addr    uint16
	cmd     [10]byte      // a command transaction: control byte, then up to nine command bytes
	page    [pageLen]byte // a page's transaction: the window commands, dataCtl, then the page: byte x holds the 8 pixels of column x, LSB on top
	frame   *fb.Mono      // the caller's frame, nil when there is none
	scratch *fb.Mono      // the one-page band over page[1:] that an unbuffered Paint draws into; nil when there is a frame
}

// Both constructors are checked at compile time against the device-side interfaces of tinygui.
var (
	_ fb.Painter    = (*Device)(nil)
	_ fb.PageWriter = (*Device)(nil)
)

// New returns a display on bus at addr (Address, normally) that holds no frame: Paint draws it a page at a time through one 141-byte
// buffer (one transaction a page). It allocates the display and its one-page band; it does not talk to the display.
func New(bus devices.I2C, addr uint16) *Device { return newDevice(bus, addr, nil) }

// NewWithBuffer returns a display on bus at addr that draws into frame, which the caller made once, as fb.NewMono(Width, Height, fb.Pages)
// (or fb.WrapMono over a static array); the frame is not copied and stays the caller's. It is an error (devices.ErrInvalidValue) if frame is
// nil, is not 128x64, is banded, or is not in the Pages layout with a lit pixel a set bit: the picture would be wrong on the panel.
// It does not talk to the display.
func NewWithBuffer(bus devices.I2C, addr uint16, frame *fb.Mono) (*Device, error) {
	if err := checkFrame(frame); err != nil {
		return nil, fmt.Errorf("ssd1306: frame: %w", err)
	}
	return newDevice(bus, addr, frame), nil
}

// newDevice is what both constructors call: frame is nil for the unbuffered display.
func newDevice(bus devices.I2C, addr uint16, frame *fb.Mono) *Device {
	d := &Device{bus: bus, addr: addr, frame: frame}
	d.page = [pageLen]byte{coCmd, 0x21, coCmd, 0, coCmd, Width - 1, coCmd, 0x22, coCmd, 0, coCmd, 0, dataCtl}
	if frame == nil {
		d.scratch = fb.WrapMono(Width, Height, fb.Pages, d.page[winLen+1:], fb.WithBand(0, 8))
	}
	return d
}

// checkFrame tells a frame the panel can take from one it cannot. The layout is not readable from a Mono, so a pixel is set and cleared and
// the bytes that move are looked at (the pixel is put back).
func checkFrame(f *fb.Mono) error {
	if f == nil {
		return fmt.Errorf("%w: nil", devices.ErrInvalidValue)
	}
	if w, h := f.Size(); w != Width || h != Height {
		return fmt.Errorf("%w: %dx%d, want %dx%d", devices.ErrInvalidValue, w, h, Width, Height)
	}
	if _, y, _, rows := f.Clip(); y != 0 || rows != Height {
		return fmt.Errorf("%w: banded", devices.ErrInvalidValue)
	}
	if len(f.Bytes()) != Width*pages {
		return fmt.Errorf("%w: %d bytes", devices.ErrInvalidValue, len(f.Bytes()))
	}
	was := f.IsLit(0, 1)
	b := f.Bytes()
	f.SetPixel(0, 1, fb.Dark)
	lo := b[0]
	f.SetPixel(0, 1, fb.Lit)
	hi := b[0]
	if was {
		f.SetPixel(0, 1, fb.Lit)
	} else {
		f.SetPixel(0, 1, fb.Dark)
	}
	// Pages, lit = 1: pixel (0,1) is bit 1 of byte 0, and only that bit moves.
	if lo&2 != 0 || hi != lo|2 {
		return fmt.Errorf("%w: not the Pages layout with lit as a set bit", devices.ErrInvalidValue)
	}
	return nil
}

func (d *Device) command(c ...byte) error {
	d.cmd[0] = cmdCtl
	n := copy(d.cmd[1:], c)
	return d.bus.Tx(d.addr, d.cmd[:1+n], nil)
}

// Configure sends the start-up sequence of a 128x64 module with its charge pump (internal supply), the image not mirrored (segment
// remap and COM scan reversed, the usual mounting), and turns the display on. The RAM is left as it is; call Paint.
func (d *Device) Configure() error {
	seq := [...][]byte{
		{0xAE},       // display off
		{0xD5, 0x80}, // clock divide ratio / oscillator
		{0xA8, 0x3F}, // multiplex: 64 rows
		{0xD3, 0x00}, // display offset 0
		{0x40},       // start line 0
		{0x8D, 0x14}, // charge pump on
		{0x20, 0x00}, // horizontal addressing mode
		{0xA1},       // segment remap: column 127 at SEG0
		{0xC8},       // COM scan direction reversed
		{0xDA, 0x12}, // COM pins: alternative
		{0x81, 0xCF}, // contrast
		{0xD9, 0xF1}, // pre-charge
		{0xDB, 0x40}, // VCOMH deselect level
		{0xA4},       // follow the RAM
		{0xA6},       // normal, not inverted
		{0x2E},       // scrolling off
		{0xAF},       // display on
	}
	for _, c := range seq {
		if err := d.command(c...); err != nil {
			return fmt.Errorf("ssd1306: configure: %w", err)
		}
	}
	return nil
}

// Paint puts the picture draw makes on the display, whichever way the display holds its pixels (fb.Painter). The picture starts from a dark
// screen on both constructors, so draw need not clear it and one draw gives the same panel on either.
//
// With a frame (NewWithBuffer) the frame is cleared, draw is called once with it, and its 8 pages are sent; the frame holds the picture
// afterwards. Without one (New) draw is called once per page, 8 times, with a canvas that is one page of the screen and starts dark: it
// must draw the whole screen each time and nothing that has to happen once a paint (read the sensor before Paint, not in draw). It
// returns the first bus error, wrapped.
func (d *Device) Paint(draw func(fb.Canvas)) error {
	if d.frame == nil {
		return fb.PaintPages(d, d.scratch, Width, Height, draw)
	}
	d.frame.Clear(fb.Dark)
	draw(d.frame)
	b := d.frame.Bytes()
	for p := range pages {
		if err := d.WritePage(p, b[p*Width:(p+1)*Width]); err != nil {
			return err
		}
	}
	return nil
}

// WritePage puts data, the 128 columns of one page in the Pages layout, on page 0..7 of the display (fb.PageWriter), in one transaction:
// the window set to that page, then the page (each command behind a Co=1 control byte, then the data control byte: datasheet 8.1.5.1).
// It is devices.ErrInvalidValue for a page or length that is not the panel's. data is copied into the display's page buffer unless it is that
// buffer already, as an unbuffered Paint has it.
func (d *Device) WritePage(page int, data []byte) error {
	if uint(page) >= pages || len(data) != Width {
		return fmt.Errorf("ssd1306: page %d with %d bytes: %w", page, len(data), devices.ErrInvalidValue)
	}
	d.page[9], d.page[11] = byte(page), byte(page) // the window's first and last page
	if unsafe.SliceData(data) != &d.page[winLen+1] {
		copy(d.page[winLen+1:], data)
	}
	if err := d.bus.Tx(d.addr, d.page[:], nil); err != nil {
		return fmt.Errorf("ssd1306: page %d: %w", page, err)
	}
	return nil
}
