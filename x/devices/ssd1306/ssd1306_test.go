package ssd1306

import (
	"errors"
	"testing"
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

func TestFlushLayout(t *testing.T) {
	b := &fakeBus{}
	d := New(b, Address)
	d.SetPixel(0, 0, true)
	d.SetPixel(5, 9, true)    // page 1, bit 1
	d.SetPixel(127, 63, true) // last byte, top bit
	d.SetPixel(128, 0, true)  // outside: ignored
	d.SetPixel(0, -1, true)
	if err := d.Flush(); err != nil {
		t.Fatal(err)
	}
	if len(b.txs) != 2 {
		t.Fatalf("%d transactions, want the window and one frame", len(b.txs))
	}
	win := b.txs[0].w
	if want := []byte{0x00, 0x21, 0, 127, 0x22, 0, 7}; string(win) != string(want) {
		t.Fatalf("window %x, want %x", win, want)
	}
	f := b.txs[1].w
	if len(f) != 1+1024 || f[0] != 0x40 {
		t.Fatalf("frame: %d bytes, control %#x", len(f), f[0])
	}
	if f[1] != 1 || f[1+5+128] != 2 || f[1+127+7*128] != 0x80 {
		t.Fatalf("pixels: %#x %#x %#x", f[1], f[1+5+128], f[1+127+7*128])
	}
	set := 0
	for _, v := range f[1:] {
		for ; v != 0; v &= v - 1 {
			set++
		}
	}
	if set != 3 {
		t.Fatalf("%d pixels set, want 3", set)
	}
	d.SetPixel(0, 0, false)
	if d.Pixel(0, 0) || !d.Pixel(5, 9) {
		t.Fatal("clear or read of a pixel")
	}
	d.Clear()
	if d.Pixel(5, 9) {
		t.Fatal("Clear left a pixel")
	}
}

func TestErrorsPropagate(t *testing.T) {
	for fail := 1; fail <= 2; fail++ {
		b := &fakeBus{fail: fail}
		if err := New(b, Address).Flush(); err == nil {
			t.Fatalf("transaction %d failed and Flush returned nil", fail)
		}
	}
	if err := New(&fakeBus{fail: 3}, Address).Configure(); err == nil {
		t.Fatal("a failed configure command returned nil")
	}
}

func TestText(t *testing.T) {
	d := New(&fakeBus{}, Address)
	if x := d.Int(0, 0, 1356); x != 4*CharWidth {
		t.Fatalf("Int advanced to %d", x)
	}
	if x := d.Int(0, 16, 0); x != CharWidth || !d.Pixel(1, 16+0) && !d.Pixel(1, 16+1) {
		t.Fatalf("zero: %d", x)
	}
	// '1' has its vertical stroke at column 2 of the glyph, top to bottom
	d.Clear()
	d.Char(10, 0, '1')
	for row := 0; row < 7; row++ {
		if !d.Pixel(12, row) {
			t.Fatalf("stroke missing at row %d", row)
		}
	}
	if d.Pixel(10, 3) {
		t.Fatal("a pixel outside the stroke")
	}
	if x := d.Text(0, 0, "ON Hz"); x != 5*CharWidth {
		t.Fatalf("Text advanced to %d", x)
	}
}
