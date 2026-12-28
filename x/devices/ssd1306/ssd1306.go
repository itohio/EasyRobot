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
//
// Three things a pedal-like program needs, each a separate piece that the plain display does not carry:
//
//   - WithSH1106 is an option of either constructor for the SH1106, the chip a 1 inch 128x64 module often carries instead of the SSD1306:
//     its RAM has 132 columns, it shows columns 2 to 129 and it has no window commands, so a page is addressed with 0xB0+page and a column.
//     Paint and WritePage are the same calls on both chips.
//   - Begin and Step (chunks.go) send the frame of a NewWithBuffer display in chunks of ChunkLen bytes, one a call, so a loop can run a block of
//     audio between two chunks instead of waiting 3.5 ms a page on the bus.
//   - Keeper (keeper.go) watches a display, which counts its failed writes (Errors), answers Probe and runs its start-up again with Init, and
//     brings back a panel that lost its power or its wires.
package ssd1306

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/tinygui/fb"
)

const (
	// Width and Height are the display's size in pixels.
	Width = 128
	// Height is the display's height in pixels, 64: eight pages of eight rows. A frame of another height is refused with
	// an error wrapping devices.ErrInvalidValue.
	Height = 64
	// Address is the usual 7-bit I2C address (0x3D when the module's SA0 pad is high).
	Address = 0x3C

	pages   = Height / 8
	dataCtl = 0x40 // control byte: the bytes that follow are display data
	cmdCtl  = 0x00 // control byte: the bytes that follow are commands
	coCmd   = 0x80 // control byte, Co=1: the one byte that follows is a command, then comes another control byte (datasheet 8.1.5.1, figure 8-7)

	cmdDisplayOn = 0xAF
	cmdColumns   = 0x21 // SSD1306 window: first and last column
	cmdPages     = 0x22 // SSD1306 window: first and last page

	// A page is one transaction: on the SSD1306 the window (0x21 first, last column; 0x22 first, last page) as six command bytes each behind
	// coCmd, then dataCtl and the 128 columns; on the SH1106 the page and column commands (see sh1106.go), then dataCtl and the columns. The
	// buffer is the longer of the two.
	winLen  = 2 * 6
	pageLen = winLen + 1 + Width // 141
)

// txer is the one thing of an I2C bus the display uses: a devices.I2C and a machine.I2C (txer_tinygo.go) both have it.
type txer interface {
	Tx(addr uint16, w, r []byte) error
}

var _ txer = devices.I2C(nil)

// Device is one display. The zero value is not usable: use New or NewWithBuffer.
type Device struct {
	bus     txer
	addr    uint16
	spec    *chipSpec     // the chip's start-up commands and the way it addresses a page
	cmd     [10]byte      // a command transaction: control byte, then up to nine command bytes
	page    [pageLen]byte // a page's transaction: the window commands, dataCtl, then the page: byte x holds the 8 pixels of column x, LSB on top
	dataAt  int           // index in page of the first column byte; page[dataAt-1] is dataCtl
	frame   *fb.Mono      // the caller's frame, nil when there is none
	scratch *fb.Mono      // the one-page band over the page's column bytes that an unbuffered Paint draws into; nil when there is a frame
	rx      [1]byte       // Probe's read, in the display so that a probe allocates nothing
	errs    uint32        // bus writes that failed
	next    int           // Step: the index of the next chunk of the frame
	busy    bool          // Step: a frame is being sent
}

// Both constructors are checked at compile time against the device-side interfaces of tinygui.
var (
	_ fb.Painter    = (*Device)(nil)
	_ fb.PageWriter = (*Device)(nil)
)

// New returns a display on bus at addr (Address, normally) that holds no frame: Paint draws it a page at a time through one 141-byte
// buffer (one transaction a page). It allocates the display and its one-page band; it does not talk to the display. The options (WithSH1106)
// say what chip is on the panel; with none it is an SSD1306.
func New(bus txer, addr uint16, opts ...Option) *Device {
	return newDevice(bus, addr, nil, opts)
}

// NewWithBuffer returns a display on bus at addr that draws into frame, which the caller made once, as fb.NewMono(Width, Height, fb.Pages)
// (or fb.WrapMono over a static array); the frame is not copied and stays the caller's. It is an error (devices.ErrInvalidValue) if frame is
// nil, is not 128x64, is banded, or is not in the Pages layout with a lit pixel a set bit: the picture would be wrong on the panel.
// It does not talk to the display. The options are New's.
func NewWithBuffer(bus txer, addr uint16, frame *fb.Mono, opts ...Option) (*Device, error) {
	if err := checkFrame(frame); err != nil {
		return nil, fmt.Errorf("ssd1306: frame: %w", err)
	}
	return newDevice(bus, addr, frame, opts), nil
}

// newDevice is what both constructors call: frame is nil for the unbuffered display.
func newDevice(bus txer, addr uint16, frame *fb.Mono, opts []Option) *Device {
	var c config
	for _, o := range opts {
		o(&c)
	}
	d := &Device{bus: bus, addr: addr, frame: frame, spec: &ssd1306Spec}
	if c.sh1106 {
		d.spec = &sh1106Spec
	}
	d.dataAt = copy(d.page[:], d.spec.prefix) + 1
	d.page[d.dataAt-1] = dataCtl
	if frame == nil {
		d.scratch = fb.WrapMono(Width, Height, fb.Pages, d.page[d.dataAt:d.dataAt+Width], fb.WithBand(0, 8))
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

// tx writes w to the display and counts a failure (Errors).
func (d *Device) tx(w []byte) error {
	err := d.bus.Tx(d.addr, w, nil)
	if err != nil {
		d.errs++
	}
	return err
}

func (d *Device) command(c ...byte) error {
	d.cmd[0] = cmdCtl
	n := copy(d.cmd[1:], c)
	return d.tx(d.cmd[:1+n])
}

// Errors returns how many bus writes to the display have failed since New. A Keeper watches it.
func (d *Device) Errors() uint32 { return d.errs }

// Probe reports whether the display's address answers: a device ACKs a read of one byte, an empty address does not. It is not counted as a
// failed write.
func (d *Device) Probe() bool { return d.bus.Tx(d.addr, nil, d.rx[:]) == nil }

// Probe asks the device at addr on bus for one byte and reports whether it answered. (It allocates the byte; a Device's Probe does not.)
func Probe(bus txer, addr uint16) bool {
	var b [1]byte
	return bus.Tx(addr, nil, b[:]) == nil
}

// Detect probes the two addresses a display can have, 0x3C (Address) then 0x3D, and returns the first that answers. found is false when
// neither does, and the address is then Address.
func Detect(bus txer) (addr uint16, found bool) {
	for _, a := range [...]uint16{Address, Address + 1} {
		if Probe(bus, a) {
			return a, true
		}
	}
	return Address, false
}

// Configure sends the start-up sequence of a 128x64 module with its charge pump (internal supply), the image not mirrored (segment
// remap and COM scan reversed, the usual mounting), and turns the display on. The RAM is left as it is; call Paint. It stops at the first
// failed write and returns it. (An SH1106 has its DC-DC converter on instead of a charge pump and no scrolling to turn off.)
func (d *Device) Configure() error {
	if err := d.start(true, true); err != nil {
		return fmt.Errorf("ssd1306: configure: %w", err)
	}
	return nil
}

// Init sends the same start-up as Configure, to the end: a command that fails is counted (Errors) and the others are still sent, and the
// first error is returned. It is the call to run again when a panel comes back after it lost its power: a Keeper makes it.
func (d *Device) Init() error { return d.start(false, false) }

// start sends the chip's start-up commands and then display on. scrollOff adds Configure's command that turns scrolling off (an SSD1306
// only); stop ends the sequence at the first error.
func (d *Device) start(scrollOff, stop bool) error {
	var first error
	if !d.run(d.spec.init, &first, stop) {
		return first
	}
	if scrollOff && !d.run(d.spec.configureOnly, &first, stop) {
		return first
	}
	if err := d.command(cmdDisplayOn); err != nil && first == nil {
		first = err
	}
	return first
}

// run sends cmds in order. It records the first error in first and reports whether to go on: always, unless stop and a command failed.
func (d *Device) run(cmds [][]byte, first *error, stop bool) bool {
	for _, c := range cmds {
		if err := d.command(c...); err != nil {
			if *first == nil {
				*first = err
			}
			if stop {
				return false
			}
		}
	}
	return true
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
		return fb.PaintPages((*inPlace)(d), d.scratch, Width, Height, draw)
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
// It is devices.ErrInvalidValue for a page or length that is not the panel's. data is copied into the display's page buffer.
func (d *Device) WritePage(page int, data []byte) error { return d.writePage(page, data, true) }

// inPlace is the display as an unbuffered Paint hands it to fb.PaintPages: its WritePage takes the page's columns to be already in the
// display's page buffer (the band the scratch canvas draws into) and sends them without copying. It is the same memory as the Device, so
// the conversion costs nothing, and only Paint makes one: a caller of the display's own WritePage always gets the copy.
type inPlace Device

// WritePage sends page, whose data are the columns already in the page buffer.
func (p *inPlace) WritePage(page int, data []byte) error {
	return (*Device)(p).writePage(page, data, false)
}

// writePage sends one page as a transaction; copyIn says data is the caller's and has to be copied into the page buffer first.
func (d *Device) writePage(page int, data []byte, copyIn bool) error {
	if uint(page) >= pages || len(data) != Width {
		return fmt.Errorf("ssd1306: page %d with %d bytes: %w", page, len(data), devices.ErrInvalidValue)
	}
	d.page[d.spec.pageAt[0]], d.page[d.spec.pageAt[1]] = d.spec.pageBase|byte(page), d.spec.pageBase|byte(page) // the window's first and last page, or the page command
	if copyIn {
		copy(d.page[d.dataAt:], data)
	}
	if err := d.tx(d.page[:d.dataAt+Width]); err != nil {
		return fmt.Errorf("ssd1306: page %d: %w", page, err)
	}
	return nil
}
