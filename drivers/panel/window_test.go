package panel

import (
	"bytes"
	"testing"
)

// refWindowImage is the brief's window, written out byte by byte: x 160–239
// (10 bytes per row), y 80–119; white everywhere except the black band
// y 96–103. Bit 1 white, bit 0 black, MSB the leftmost pixel.
func refWindowImage() []byte {
	var img []byte
	for y := 80; y <= 119; y++ {
		b := byte(0xFF)
		if y >= 96 && y <= 103 {
			b = 0x00
		}
		img = append(img, bytes.Repeat([]byte{b}, 10)...)
	}
	return img
}

func TestWindowImageIsTheRectangle(t *testing.T) {
	img := WindowImage()
	if !bytes.Equal(img[:], refWindowImage()) {
		t.Fatalf("window image\n% X\nwant\n% X", img[:], refWindowImage())
	}
}

// refWindowFrame is the whole glass `pattern window` must leave: a white page
// (bit 1) with the window's 400 bytes at frame bytes 20–29 of rows 80–119.
func refWindowFrame() []byte {
	frame := bytes.Repeat([]byte{0xFF}, RowBytes*Height)
	img := refWindowImage()
	for row := range 40 {
		copy(frame[(80+row)*RowBytes+20:], img[row*10:row*10+10])
	}
	return frame
}

// fastWindow is the byte stream `pattern window` must send after the reset:
// the partial setup (50 D7), an all-white old plane and the white page with
// the window as the new plane, both over the whole glass, then partial mode
// with the window x 160–239, y 80–119, the five DU tables, 17 A5 and partial
// mode off. No GC tables, no 0x12, no deep sleep, and no full update before it.
var fastWindow = []struct {
	cmd  byte
	data []byte
}{
	{0x00, []byte{0x3F, 0x4D}},
	{0x01, []byte{0x03, 0x10, 0x3F, 0x3F, 0x03}},
	{0x06, []byte{0x96, 0x96, 0x29}},
	{0x30, []byte{0x09}},
	{0x61, []byte{0x01, 0x90, 0x01, 0x2C}},
	{0x82, []byte{0x05}},
	{0x50, []byte{0xD7}},
	{0x60, []byte{0x22}},
	{0xE3, []byte{0x88}},
	{0x10, bytes.Repeat([]byte{0xFF}, RowBytes*Height)},
	{0x13, refWindowFrame()},
	{0x91, nil},
	{0x90, []byte{0x00, 0xA0, 0x00, 0xEF, 0x00, 0x50, 0x00, 0x77, 0x01}},
	{0x20, duTable(0x14)},
	{0x21, duTable(0x14)},
	{0x22, duTable(0x94)},
	{0x23, duTable(0x54)},
	{0x24, duTable(0x14)},
	{0x17, []byte{0xA5}},
	{0x92, nil},
}

// TestWindowEndsWithTheFastPartial: the last update is the fast window, a
// partial refresh with the DU tables over both fully written planes, and
// low_ms is its time.
func TestWindowEndsWithTheFastPartial(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.lowAfter = map[byte]int{0x17: 558}
	lowMs, err := d.Window()
	if err != nil {
		t.Fatal(err)
	}
	if lowMs != 558 {
		t.Fatalf("answered low %d ms, want the fast window's 558", lowMs)
	}
	if len(w.cmds) != len(fastWindow) {
		t.Fatalf("commands % X, want the fast window (%d commands)", w.cmds, len(fastWindow))
	}
	for i, c := range fastWindow {
		if w.cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.cmds[i], c.cmd, w.cmds)
		}
		if !bytes.Equal(w.data[i], c.data) {
			t.Fatalf("command %d %#02x data differs (%d bytes, want %d)", i, c.cmd, len(w.data[i]), len(c.data))
		}
	}
}

// windowCall runs one `pattern window` call with a refresh that works (ok)
// or never pulls BUSY low, and returns its answer.
func windowCall(c *PartialCounter, boot Boot, d *SSD1683, w *wire, ok bool) string {
	w.lowAfter = noRefresh
	if ok {
		w.lowAfter = activeLow
	}
	var buf [64]byte
	return string(AppendWindow(buf[:0], c.Window(boot, d)))
}

// TestPatternWindowCount: an ok fast window is a partial update and adds one
// to the count; err busy leaves it; the full update still comes once the
// count has reached 4, and a window after it counts from 0 again.
func TestPatternWindowCount(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	steps := []struct {
		window, ok bool
		want       string
	}{
		{false, true, "ok partial low_ms=3000 count=1\n"},
		{false, true, "ok partial low_ms=3000 count=2\n"},
		{true, true, "ok window low_ms=3000 count=3\n"},
		{true, false, "err busy low_ms=0 count=3\n"},
		{false, true, "ok partial low_ms=3000 count=4\n"},
		{false, true, "ok full low_ms=3000 count=0\n"},
		{true, true, "ok window low_ms=3000 count=1\n"},
	}
	for i, s := range steps {
		w.cmds, w.data = nil, nil
		var got string
		if s.window {
			got = windowCall(&c, boot, d, w, s.ok)
		} else {
			got = partialCall(&c, boot, d, w, s.ok)
		}
		if got != s.want {
			t.Fatalf("call %d answered %q, want %q", i+1, got, s.want)
		}
	}
}

func TestParseWindow(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern window\r\n"); len(got) != 1 || got[0] != CommandWindow {
		t.Fatalf("got %v, want [CommandWindow]", got)
	}
}
