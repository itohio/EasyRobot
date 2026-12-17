// Package ssd1306test is a fake SSD1306 panel behind devices.I2C for tests: it models the display RAM, so a test can compare what
// a driver leaves on the panel without knowing how the driver got it there.
package ssd1306test

import (
	"errors"
)

// Geometry of the 128x64 panel: 8 pages of 128 columns, one byte a column, bit 0 the top row of the page.
const (
	Width   = 128
	Height  = 64
	Pages   = Height / 8
	RAMSize = Width * Pages
)

// Control bytes of a transaction (datasheet 8.1.5.2): the bytes after Cmd are commands, after Data display data.
const (
	Cmd  = 0x00
	Data = 0x40
)

// Panel is the panel's RAM and its address window. It models horizontal addressing, the mode the driver configures:
// the column pointer runs from the window's first column to its last, then the page pointer advances and the column returns to the
// first, and after the last page the pointer wraps to the first page of the window. The zero value is a panel with its
// window set to the whole screen.
type Panel struct {
	RAM [RAMSize]byte

	// Txs counts the transactions, DataBytes the display bytes written, Commands the command bytes seen.
	Txs, DataBytes, Commands int
	// Fail is the 1-based transaction number that returns an error; 0 for none.
	Fail int

	col0, col1, page0, page1 int
	col, page                int
	windowSet                bool
}

// errNack is the error a failing transaction returns.
var errNack = errors.New("ssd1306test: nack")

// argc is how many argument bytes each multi-byte command takes; the others take none.
func argc(cmd byte) int {
	switch cmd {
	case 0x21, 0x22:
		return 2
	case 0x20, 0x81, 0xA8, 0xD3, 0x8D, 0xD5, 0xD9, 0xDA, 0xDB:
		return 1
	}
	return 0
}

func (p *Panel) reset() {
	if !p.windowSet {
		p.col0, p.col1, p.page0, p.page1 = 0, Width-1, 0, Pages-1
		p.col, p.page = 0, 0
		p.windowSet = true
	}
}

// Tx implements devices.I2C. A transaction is a control byte, then either commands (0x00) or display data (0x40). Anything else,
// an empty write, or a read is an error: the driver never sends them.
func (p *Panel) Tx(addr uint16, w, r []byte) error {
	p.Txs++
	if p.Fail != 0 && p.Txs == p.Fail {
		return errNack
	}
	if len(w) == 0 || len(r) != 0 {
		return errors.New("ssd1306test: a transaction is a write of a control byte and its bytes")
	}
	p.reset()
	switch w[0] {
	case Cmd:
		for b := w[1:]; len(b) > 0; {
			cmd := b[0]
			n := argc(cmd)
			if len(b) < 1+n {
				return errors.New("ssd1306test: a command is missing its arguments")
			}
			p.Commands += 1 + n
			switch cmd {
			case 0x21:
				p.col0, p.col1, p.col = int(b[1]), int(b[2]), int(b[1])
			case 0x22:
				p.page0, p.page1, p.page = int(b[1]), int(b[2]), int(b[1])
			}
			b = b[1+n:]
		}
	case Data:
		for _, v := range w[1:] {
			p.RAM[p.page*Width+p.col] = v
			p.DataBytes++
			p.col++
			if p.col > p.col1 {
				p.col = p.col0
				p.page++
				if p.page > p.page1 {
					p.page = p.page0
				}
			}
		}
	default:
		return errors.New("ssd1306test: unknown control byte")
	}
	return nil
}

// ReadRegister implements devices.I2C; a panel has no registers to read.
func (p *Panel) ReadRegister(addr uint8, reg uint8, buf []byte) error {
	return errors.New("ssd1306test: the panel cannot be read")
}

// WriteRegister implements devices.I2C as a write of reg then buf.
func (p *Panel) WriteRegister(addr uint8, reg uint8, buf []byte) error {
	return p.Tx(uint16(addr), append([]byte{reg}, buf...), nil)
}

// Lit reports whether the pixel at x, y is lit in the RAM; outside the panel it is false.
func (p *Panel) Lit(x, y int) bool {
	if uint(x) >= Width || uint(y) >= Height {
		return false
	}
	return p.RAM[x+(y/8)*Width]>>uint(y%8)&1 != 0
}

// Transfer is the 1025-byte transfer the old driver sent for a whole frame: the data control byte, then the RAM.
func (p *Panel) Transfer() []byte { return append([]byte{Data}, p.RAM[:]...) }
