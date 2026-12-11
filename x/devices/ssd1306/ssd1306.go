// Package ssd1306 drives a 128x64 SSD1306 OLED on I2C with a frame buffer and nothing that allocates after New: the buffer is the data
// transfer itself (a control byte followed by the 1024 bytes of the frame), so Flush is one bus transaction and no copy. It is for a
// program, like the I2S audio tests, that must show that it makes no heap allocation after start-up.
package ssd1306

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

const (
	// Width and Height are the display's size in pixels.
	Width  = 128
	Height = 64
	// Address is the usual 7-bit I2C address (0x3D when the module's SA0 pad is high).
	Address = 0x3C

	pages    = Height / 8
	dataCtl  = 0x40 // control byte: the bytes that follow are display data
	cmdCtl   = 0x00 // control byte: the bytes that follow are commands
	frameLen = Width * pages
)

// Device is one display. The zero value is not usable: use New.
type Device struct {
	bus  devices.I2C
	addr uint16
	cmd  [10]byte           // a command transaction: control byte, then up to nine command bytes
	tx   [1 + frameLen]byte // dataCtl, then the frame: byte x + 128*page holds the 8 pixels of column x in that page, LSB on top
}

// New returns a display on bus at addr (Address, normally). It makes the only allocation; it does not talk to the display.
func New(bus devices.I2C, addr uint16) *Device {
	d := &Device{bus: bus, addr: addr}
	d.tx[0] = dataCtl
	return d
}

func (d *Device) command(c ...byte) error {
	d.cmd[0] = cmdCtl
	n := copy(d.cmd[1:], c)
	return d.bus.Tx(d.addr, d.cmd[:1+n], nil)
}

// Configure sends the start-up sequence of a 128x64 module with its charge pump (internal supply), the image not mirrored (segment
// remap and COM scan reversed, the usual mounting), and turns the display on. The frame is left as it is; call Clear and Flush.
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

// Clear empties the frame buffer.
func (d *Device) Clear() { clear(d.tx[1:]) }

// SetPixel sets or clears a pixel of the frame buffer; outside the display it does nothing.
func (d *Device) SetPixel(x, y int, on bool) {
	if uint(x) >= Width || uint(y) >= Height {
		return
	}
	i := 1 + x + (y/8)*Width
	if on {
		d.tx[i] |= 1 << uint(y%8)
	} else {
		d.tx[i] &^= 1 << uint(y%8)
	}
}

// Pixel reports whether a pixel of the frame buffer is set.
func (d *Device) Pixel(x, y int) bool {
	if uint(x) >= Width || uint(y) >= Height {
		return false
	}
	return d.tx[1+x+(y/8)*Width]>>uint(y%8)&1 != 0
}

// Flush sends the frame buffer to the display: the window is set to the whole screen, then the frame goes in one transaction.
func (d *Device) Flush() error {
	if err := d.command(0x21, 0, Width-1, 0x22, 0, pages-1); err != nil { // column and page address ranges
		return fmt.Errorf("ssd1306: window: %w", err)
	}
	if err := d.bus.Tx(d.addr, d.tx[:], nil); err != nil {
		return fmt.Errorf("ssd1306: frame: %w", err)
	}
	return nil
}
