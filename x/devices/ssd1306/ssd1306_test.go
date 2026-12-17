package ssd1306

import (
	"errors"
	"testing"

	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/ssd1306/ssd1306test"
	"github.com/itohio/tinygui/fb"
)

type tx struct{ w []byte }

type fakeBus struct {
	txs  []tx
	fail int // the transaction number (1-based) that fails, 0 for none
}

func (b *fakeBus) Tx(addr uint16, w, r []byte) error {
	b.txs = append(b.txs, tx{append([]byte(nil), w...)})
	if len(b.txs) == b.fail {
		return errors.New("nack")
	}
	return nil
}
func (b *fakeBus) ReadRegister(addr uint8, reg uint8, buf []byte) error  { return nil }
func (b *fakeBus) WriteRegister(addr uint8, reg uint8, buf []byte) error { return nil }

// both kinds of display over one bus, by name.
func displays(t testing.TB, bus devices.I2C) map[string]*Device {
	t.Helper()
	buffered, err := NewWithBuffer(bus, Address, fb.NewMono(Width, Height, fb.Pages))
	if err != nil {
		t.Fatal(err)
	}
	return map[string]*Device{"New": New(bus, Address), "NewWithBuffer": buffered}
}

// drawPicture is picture p as a draw function: a dark screen, then the picture's pixels.
func drawPicture(p picture) func(fb.Canvas) {
	return func(c fb.Canvas) {
		c.Fill(0, 0, Width, Height, fb.Dark)
		p.draw(func(x, y int, on bool) {
			if uint(x) >= Width || uint(y) >= Height {
				return
			}
			if on {
				c.SetPixel(int16(x), int16(y), fb.Lit)
			} else {
				c.SetPixel(int16(x), int16(y), fb.Dark)
			}
		})
	}
}

func TestConfigureEndsDisplayOn(t *testing.T) {
	b := &fakeBus{}
	d := New(b, Address)
	if err := d.Configure(); err != nil {
		t.Fatal(err)
	}
	first, last := b.txs[0].w, b.txs[len(b.txs)-1].w
	if first[0] != 0x00 || first[1] != 0xAE || last[0] != 0x00 || last[1] != 0xAF {
		t.Fatalf("first %x last %x: want display off first, on last, each a command transaction", first, last)
	}
	var multiplex, pump bool
	for _, x := range b.txs {
		if x.w[1] == 0xA8 && x.w[2] == 0x3F {
			multiplex = true
		}
		if x.w[1] == 0x8D && x.w[2] == 0x14 {
			pump = true
		}
	}
	if !multiplex || !pump {
		t.Fatalf("multiplex 64 rows %v, charge pump %v", multiplex, pump)
	}
}

// the 20 pictures through either constructor leave the RAM the frame-buffer driver left.
func TestPicturesThroughBothConstructorsLeaveTheCapturedRAM(t *testing.T) {
	want := expectedFrames(t)
	for name := range displays(t, &fakeBus{}) {
		var panel ssd1306test.Panel
		d := displays(t, &panel)[name]
		for i, p := range pictures {
			if err := d.Paint(drawPicture(p)); err != nil {
				t.Fatal(name, p.name, err)
			}
			diff(t, name+": "+p.name, panel.RAM[:], want[i])
		}
	}
}

// a display with a frame and one without, drawn on in turn: the same panel RAM at every step, whatever was on the panel before.
func TestPaintReplacesWhatWasOnThePanel(t *testing.T) {
	want := expectedFrames(t)
	order := []int{14, 0, 1, 19, 3, 15, 2, 8}
	for name := range displays(t, &fakeBus{}) {
		var panel ssd1306test.Panel
		d := displays(t, &panel)[name]
		for _, i := range order {
			if err := d.Paint(drawPicture(pictures[i])); err != nil {
				t.Fatal(err)
			}
			diff(t, name+" after "+pictures[i].name, panel.RAM[:], want[i])
		}
	}
}

// each page is ONE transaction: every command byte behind a 0x80 control byte (Co=1), then 0x40 and the 128 columns (datasheet
// 8.1.5.1, figure 8-7): 6 commands of 2 bytes, the data control byte and 128 data bytes.
func TestPaintIsOneTransactionPerPage(t *testing.T) {
	for name, d := range displays(t, nil) {
		b := &fakeBus{}
		d.bus = b
		if err := d.Paint(drawPicture(pictures[6])); err != nil {
			t.Fatal(err)
		}
		if len(b.txs) != pages {
			t.Fatalf("%s: %d transactions, want one for each of %d pages", name, len(b.txs), pages)
		}
		for p := range pages {
			w := b.txs[p].w
			if len(w) != 12+1+Width {
				t.Fatalf("%s: page %d: %d bytes, want 141", name, p, len(w))
			}
			if want := []byte{0x80, 0x21, 0x80, 0, 0x80, 127, 0x80, 0x22, 0x80, byte(p), 0x80, byte(p), 0x40}; string(w[:13]) != string(want) {
				t.Fatalf("%s: page %d starts %x, want %x", name, p, w[:13], want)
			}
		}
	}
}

// draw is called once with a frame, once a page without one.
func TestDrawCallsPerPaint(t *testing.T) {
	for name, d := range displays(t, &fakeBus{}) {
		n := 0
		if err := d.Paint(func(fb.Canvas) { n++ }); err != nil {
			t.Fatal(err)
		}
		if want := map[string]int{"New": pages, "NewWithBuffer": 1}[name]; n != want {
			t.Errorf("%s: draw called %d times, want %d", name, n, want)
		}
	}
}

// Paint starts from a dark screen on both constructors: what an earlier paint left, in the frame or on the panel, is not in the next one, and a
// draw that draws nothing leaves a dark panel. The caller's frame holds the last picture afterwards.
func TestPaintStartsDarkForBoth(t *testing.T) {
	for name := range displays(t, &fakeBus{}) {
		var panel ssd1306test.Panel
		d := displays(t, &panel)[name]
		if err := d.Paint(func(c fb.Canvas) { c.SetPixel(3, 4, fb.Lit) }); err != nil {
			t.Fatal(err)
		}
		if !panel.Lit(3, 4) {
			t.Fatalf("%s: the first pixel is not on the panel", name)
		}
		if err := d.Paint(func(c fb.Canvas) { c.SetPixel(5, 6, fb.Lit) }); err != nil {
			t.Fatal(err)
		}
		if panel.Lit(3, 4) || !panel.Lit(5, 6) {
			t.Fatalf("%s: the second paint kept the first one's pixel, or lost its own", name)
		}
		for i, v := range panel.RAM {
			if v != 0 && i != 5 {
				t.Fatalf("%s: RAM byte %d = %#x: only one pixel should be set", name, i, v)
			}
		}
		if err := d.Paint(func(fb.Canvas) {}); err != nil {
			t.Fatal(err)
		}
		if panel.RAM != [ssd1306test.RAMSize]byte{} {
			t.Fatalf("%s: an empty draw left pixels on the panel", name)
		}
	}
	frame := fb.NewMono(Width, Height, fb.Pages)
	d, err := NewWithBuffer(&ssd1306test.Panel{}, Address, frame)
	if err != nil {
		t.Fatal(err)
	}
	if err := d.Paint(func(c fb.Canvas) { c.SetPixel(3, 4, fb.Lit) }); err != nil {
		t.Fatal(err)
	}
	if !frame.IsLit(3, 4) {
		t.Fatal("the frame does not hold what the last paint drew")
	}
}

// two constructors, one contract: the same draws that never clear the screen themselves, painted in turn through New and NewWithBuffer, leave
// the same RAM after each paint, and it is what the captured picture was.
func TestSameDrawsLeaveTheSameRAMThroughBothConstructors(t *testing.T) {
	want := expectedFrames(t)
	var a, b ssd1306test.Panel
	unbuffered := New(&a, Address)
	buffered, err := NewWithBuffer(&b, Address, fb.NewMono(Width, Height, fb.Pages))
	if err != nil {
		t.Fatal(err)
	}
	for _, i := range []int{14, 1, 19, 0, 15, 3, 7, 16, 2} {
		draw := func(c fb.Canvas) {
			pictures[i].draw(func(x, y int, on bool) {
				if uint(x) < Width && uint(y) < Height {
					if on {
						c.SetPixel(int16(x), int16(y), fb.Lit)
					} else {
						c.SetPixel(int16(x), int16(y), fb.Dark)
					}
				}
			})
		}
		if err := unbuffered.Paint(draw); err != nil {
			t.Fatal(err)
		}
		if err := buffered.Paint(draw); err != nil {
			t.Fatal(err)
		}
		if a.RAM != b.RAM {
			t.Fatalf("after %s: New and NewWithBuffer left different RAM", pictures[i].name)
		}
		diff(t, "after "+pictures[i].name, a.RAM[:], want[i])
	}
}

func TestPaintReturnsTheBusError(t *testing.T) {
	for name := range displays(t, &fakeBus{}) {
		for fail := 1; fail <= pages; fail++ {
			b := &fakeBus{fail: fail}
			err := displays(t, b)[name].Paint(drawPicture(pictures[6]))
			if err == nil || err.Error() == "" {
				t.Fatalf("%s: transaction %d failed and Paint returned nil", name, fail)
			}
			if len(b.txs) != fail {
				t.Fatalf("%s: %d transactions made after transaction %d failed, want it to stop", name, len(b.txs), fail)
			}
		}
	}
	if err := New(&fakeBus{fail: 3}, Address).Configure(); err == nil {
		t.Fatal("a failed configure command returned nil")
	}
}

func TestWritePageIsOnePageAndLeavesTheOthers(t *testing.T) {
	var panel ssd1306test.Panel
	d := New(&panel, Address)
	data := make([]byte, Width)
	for i := range data {
		data[i] = byte(i + 1)
	}
	for _, page := range []int{5, 0, 7} { // not in order
		if err := d.WritePage(page, data); err != nil {
			t.Fatal(err)
		}
	}
	for page := range pages {
		for x := range Width {
			want := byte(0)
			if page == 5 || page == 0 || page == 7 {
				want = byte(x + 1)
			}
			if got := panel.RAM[page*Width+x]; got != want {
				t.Fatalf("page %d column %d = %d, want %d", page, x, got, want)
			}
		}
	}
	data[0] = 99 // the display copied it: a later change of the caller's slice is not on the panel
	if panel.RAM[5*Width] != 1 {
		t.Fatal("WritePage kept a reference to the caller's data")
	}
}

func TestWritePageRefusesWhatIsNotAPage(t *testing.T) {
	b := &fakeBus{}
	d := New(b, Address)
	for _, c := range []struct {
		page, n int
	}{{-1, Width}, {pages, Width}, {0, Width - 1}, {0, Width + 1}, {0, 0}} {
		if err := d.WritePage(c.page, make([]byte, c.n)); !errors.Is(err, devices.ErrInvalidValue) {
			t.Errorf("page %d, %d bytes: %v, want devices.ErrInvalidValue", c.page, c.n, err)
		}
	}
	if len(b.txs) != 0 {
		t.Fatalf("%d transactions for refused pages", len(b.txs))
	}
}

func TestNewWithBufferRefusesAFrameThePanelCannotShow(t *testing.T) {
	bad := map[string]*fb.Mono{
		"nil":          nil,
		"64x64":        fb.NewMono(64, 64, fb.Pages),
		"128x32":       fb.NewMono(128, 32, fb.Pages),
		"banded":       fb.NewMono(128, 64, fb.Pages, fb.WithBand(0, 8)),
		"rows layout":  fb.NewMono(128, 64, fb.Rows),
		"lit is a 0":   fb.NewMono(128, 64, fb.Pages, fb.WithLitZero()),
		"rows lit 0":   fb.NewMono(128, 64, fb.Rows, fb.WithLitZero()),
		"wrong height": fb.NewMono(128, 128, fb.Pages),
	}
	for name, f := range bad {
		d, err := NewWithBuffer(&fakeBus{}, Address, f)
		if !errors.Is(err, devices.ErrInvalidValue) || d != nil {
			t.Errorf("%s: got %v, %v; want nil and devices.ErrInvalidValue", name, d, err)
		}
	}
}

// the check of the frame must not change it: a pixel of the frame that was lit stays lit, and one that was dark stays dark.
func TestNewWithBufferLeavesTheFrameAsItWas(t *testing.T) {
	for _, lit := range []bool{false, true} {
		f := fb.NewMono(Width, Height, fb.Pages)
		f.SetPixel(0, 1, fb.Dark)
		if lit {
			f.SetPixel(0, 1, fb.Lit)
		}
		f.SetPixel(0, 0, fb.Lit)
		before := append([]byte(nil), f.Bytes()...)
		if _, err := NewWithBuffer(&fakeBus{}, Address, f); err != nil {
			t.Fatal(err)
		}
		if string(f.Bytes()) != string(before) {
			t.Fatalf("frame changed by the check (pixel (0,1) lit %v)", lit)
		}
	}
}

func TestNewTouchesNoBus(t *testing.T) {
	b := &fakeBus{}
	New(b, Address)
	if _, err := NewWithBuffer(b, Address, fb.NewMono(Width, Height, fb.Pages)); err != nil {
		t.Fatal(err)
	}
	if len(b.txs) != 0 {
		t.Fatalf("%d transactions from the constructors", len(b.txs))
	}
}

// Paint makes no allocation after construction, with a frame or without.
func TestPaintAllocsPerRun(t *testing.T) {
	var panel ssd1306test.Panel
	draw := func(c fb.Canvas) { // a draw of its own that allocates nothing, so what is counted is Paint
		c.Fill(0, 0, Width, Height, fb.Dark)
		for x := range int16(Width) {
			c.SetPixel(x, x/2, fb.Lit)
		}
	}
	for name, d := range displays(t, &panel) {
		if n := testing.AllocsPerRun(20, func() {
			if err := d.Paint(draw); err != nil {
				t.Fatal(err)
			}
		}); n != 0 {
			t.Errorf("%s: Paint allocates %v a call", name, n)
		}
	}
}
