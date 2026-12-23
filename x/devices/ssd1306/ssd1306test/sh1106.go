package ssd1306test

import "errors"

// SH1106 geometry: 132 columns of RAM a page, the panel shows columns 2 to 129.
const (
	SH1106Columns = 132
	// SH1106Offset is the first visible column.
	SH1106Offset  = 2
	SH1106RAMSize = SH1106Columns * Pages
)

// SH1106Panel is a fake SH1106 behind devices.I2C. It has no address window: a page is chosen by 0xB0+page and the column pointer by two
// nibble commands (0x00+low, 0x10+high), data fills the page from there and the pointer runs on. The window commands of the SSD1306 (0x21,
// 0x22) are an error, as is data past the 132nd column, so a driver that sends the SSD1306's transactions to it fails a test instead of
// coming out shifted on a real panel. The zero value is a panel at page 0, column 0.
type SH1106Panel struct {
	RAM [SH1106RAMSize]byte

	// Txs counts the transactions, DataBytes the display bytes written, Commands the command bytes seen.
	Txs, DataBytes, Commands int
	// Fail is the 1-based transaction number that returns an error; 0 for none.
	Fail int

	page, col     int
	need, got     int
	cmd           byte
	overflow, bad error
}

// command takes one command byte: a page, a column nibble, or a command with arguments.
func (p *SH1106Panel) command(v byte) {
	p.Commands++
	if p.need > p.got {
		p.got++
		if p.got == p.need {
			p.need, p.got = 0, 0
		}
		return
	}
	switch {
	case v == 0x21 || v == 0x22:
		p.bad = errors.New("ssd1306test: the SH1106 has no window commands")
	case v >= 0xB0 && v <= 0xB7:
		p.page = int(v & 7)
	case v < 0x10:
		p.col = p.col&^0x0F | int(v)
	case v < 0x20:
		p.col = p.col&0x0F | int(v&0x0F)<<4
	default:
		p.cmd, p.need, p.got = v, argc(v), 0
		if v == 0xAD {
			p.need = 1
		}
	}
}

func (p *SH1106Panel) data(v byte) {
	p.DataBytes++
	if p.col >= SH1106Columns {
		p.overflow = errors.New("ssd1306test: data past the 132nd column of the SH1106's page")
		return
	}
	p.RAM[p.page*SH1106Columns+p.col] = v
	p.col++
}

// Tx implements devices.I2C. A transaction is control bytes each followed by its commands or display data, as Panel takes them.
func (p *SH1106Panel) Tx(addr uint16, w, r []byte) error {
	p.Txs++
	if p.Fail != 0 && p.Txs == p.Fail {
		return errNack
	}
	if len(w) == 0 || len(r) != 0 {
		return errors.New("ssd1306test: a transaction is a write of a control byte and its bytes")
	}
	p.need, p.got, p.bad, p.overflow = 0, 0, nil, nil
	if err := walk(w, p.command, p.data); err != nil {
		return err
	}
	if p.bad != nil {
		return p.bad
	}
	if p.overflow != nil {
		return p.overflow
	}
	if p.need > p.got {
		p.need, p.got = 0, 0
		return errors.New("ssd1306test: a command is missing its arguments")
	}
	return nil
}

// ReadRegister implements devices.I2C; a panel has no registers to read.
func (p *SH1106Panel) ReadRegister(addr uint8, reg uint8, buf []byte) error {
	return errors.New("ssd1306test: the panel cannot be read")
}

// WriteRegister implements devices.I2C as a write of reg then buf.
func (p *SH1106Panel) WriteRegister(addr uint8, reg uint8, buf []byte) error {
	return p.Tx(uint16(addr), append([]byte{reg}, buf...), nil)
}

// Visible returns what the panel shows: columns 2 to 129 of each page, in the layout of Panel.RAM (a byte a column, 8 pages of 128).
func (p *SH1106Panel) Visible() [RAMSize]byte {
	var v [RAMSize]byte
	for pg := range Pages {
		copy(v[pg*Width:(pg+1)*Width], p.RAM[pg*SH1106Columns+SH1106Offset:])
	}
	return v
}
