package ssd1306

// Chip is the controller on the panel. A 1 inch 128x64 module often carries an SH1106, which looks like an SSD1306 on the bus but has 132
// columns of RAM, shows columns 2 to 129 and has no window commands (0x21, 0x22): a picture sent the SSD1306 way comes out shifted or torn.
type Chip uint8

const (
	// ChipSSD1306 is the default.
	ChipSSD1306 Chip = iota
	// ChipSH1106 is what WithSH1106 selects.
	ChipSH1106
)

// String is the chip's name.
func (c Chip) String() string {
	if c == ChipSH1106 {
		return "SH1106"
	}
	return "SSD1306"
}

// Option changes how New or NewWithBuffer builds a display.
type Option func(*config)

// config is what the options set.
type config struct{ sh1106 bool }

// WithSH1106 builds the display for an SH1106: a page is addressed with 0xB0+page and the first visible column (2), and the start-up turns
// the DC-DC converter on (0xAD 0x8B) instead of the charge pump. Paint, WritePage, Begin and Step are the same calls as on an SSD1306.
func WithSH1106() Option { return func(c *config) { c.sh1106 = true } }

// Chip returns the controller the display was built for.
func (d *Device) Chip() Chip { return d.spec.chip }

// sh1106ColumnOffset is where the SH1106's visible columns start in its 132-column RAM.
const sh1106ColumnOffset = 2

// chipSpec is what differs between the two chips; a Device holds a pointer to one of the two below and has no chip test of its own.
type chipSpec struct {
	chip Chip
	// init is the start-up commands before display on: one transaction each, a command and its arguments.
	init [][]byte
	// configureOnly are commands Configure sends after init and Init does not.
	configureOnly [][]byte
	// prefix is the start of a page's transaction: the commands that address the page, each behind coCmd; dataCtl follows it.
	prefix []byte
	// pageAt are the two places in the prefix that hold the page number (the first and last page of an SSD1306's window, or the SH1106's page
	// command twice), as pageBase|page.
	pageAt   [2]int
	pageBase byte
	// pageAddressed is true when the chip has no window: each page of a frame is addressed by itself, so a frame sent in chunks (Step) needs
	// the page command before the first chunk of each page, not one window before the first.
	pageAddressed bool
}

var (
	// ssd1306Spec: horizontal addressing, charge pump on, a window of the whole screen per page.
	ssd1306Spec = chipSpec{
		chip: ChipSSD1306,
		init: [][]byte{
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
		},
		configureOnly: [][]byte{{0x2E}}, // scrolling off
		prefix:        []byte{coCmd, cmdColumns, coCmd, 0, coCmd, Width - 1, coCmd, cmdPages, coCmd, 0, coCmd, 0},
		pageAt:        [2]int{9, 11},
	}
	// sh1106Spec: no horizontal addressing, DC-DC on, each page addressed by 0xB0+page and its first column.
	sh1106Spec = chipSpec{
		chip: ChipSH1106,
		init: [][]byte{
			{0xAE},
			{0xD5, 0x80},
			{0xA8, 0x3F},
			{0xD3, 0x00},
			{0x40},
			{0xAD, 0x8B}, // DC-DC on
			{0xA1},
			{0xC8},
			{0xDA, 0x12},
			{0x81, 0xCF},
			{0xD9, 0xF1},
			{0xDB, 0x40},
			{0xA4},
			{0xA6},
		},
		prefix:        []byte{coCmd, 0xB0, coCmd, sh1106ColumnOffset & 0x0F, coCmd, 0x10 | sh1106ColumnOffset>>4},
		pageAt:        [2]int{1, 1},
		pageBase:      0xB0,
		pageAddressed: true,
	}
)
