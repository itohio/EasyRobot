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

// Control byte of a transaction (datasheet 8.1.5.1, figure 8-7, pages 20 and 21): bit 7 is Co, bit 6 is D/C#, the other six are 0.
// With Co = 0 every byte after it is of the kind D/C# says, to the end of the transaction. With Co = 1 exactly one byte follows, and then
// another control byte. So a transaction can mix commands and display data: 0x80 before each command byte, then 0x40 and the data.
const (
	Cmd  = 0x00 // Co = 0, D/C# = 0: the rest are commands
	Data = 0x40 // Co = 0, D/C# = 1: the rest are display data
	// CoCmd is Co = 1, D/C# = 0: the one byte that follows is a command, then comes another control byte.
	CoCmd = 0x80
	// CoData is Co = 1, D/C# = 1: the one byte that follows is display data, then comes another control byte.
	CoData = 0xC0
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
	cmd                      byte    // the multi-byte command being received, when need > got
	args                     [2]byte // its arguments so far
	need, got                int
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

// command takes one command byte: the start of a command, or the next argument of the one before (also across Co = 1 control bytes).
func (p *Panel) command(v byte) {
	p.Commands++
	if p.need > p.got {
		p.args[p.got] = v
		p.got++
	} else {
		p.cmd, p.need, p.got = v, argc(v), 0
	}
	if p.got < p.need {
		return
	}
	switch p.cmd {
	case 0x21:
		p.col0, p.col1, p.col = int(p.args[0]), int(p.args[1]), int(p.args[0])
	case 0x22:
		p.page0, p.page1, p.page = int(p.args[0]), int(p.args[1]), int(p.args[0])
	}
	p.need, p.got = 0, 0
}

func (p *Panel) data(v byte) {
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

// Tx implements devices.I2C. A transaction is control bytes each followed by its commands or display data (see Cmd and CoCmd). A control
// byte with other bits set, a Co = 1 control byte with no byte after it, a command cut short at the end of the transaction, an empty
// write or a read is an error: the driver never sends them.
func (p *Panel) Tx(addr uint16, w, r []byte) error {
	p.Txs++
	if p.Fail != 0 && p.Txs == p.Fail {
		return errNack
	}
	if len(w) == 0 || len(r) != 0 {
		return errors.New("ssd1306test: a transaction is a write of a control byte and its bytes")
	}
	p.reset()
	p.need, p.got = 0, 0
	if err := walk(w, p.command, p.data); err != nil {
		return err
	}
	if p.need > p.got {
		p.need, p.got = 0, 0
		return errors.New("ssd1306test: a command is missing its arguments")
	}
	return nil
}

// walk splits one write into its control bytes and what each covers, and calls command or data for every byte. A control byte with other bits
// set, or a Co = 1 control byte with no byte after it, is an error.
func walk(w []byte, command, data func(byte)) error {
	for b := w; len(b) > 0; {
		ctl := b[0]
		b = b[1:]
		if ctl&0x3F != 0 {
			return errors.New("ssd1306test: unknown control byte")
		}
		body := b
		if ctl&0x80 != 0 { // Co = 1: one byte, then a control byte
			if len(b) == 0 {
				return errors.New("ssd1306test: a Co=1 control byte has no byte after it")
			}
			body = b[:1]
		}
		b = b[len(body):]
		for _, v := range body {
			if ctl&0x40 != 0 {
				data(v)
			} else {
				command(v)
			}
		}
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
