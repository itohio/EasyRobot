package panel

import (
	"bytes"
	"fmt"
	"testing"
)

// refWindowImage is the brief's window, written out byte by byte: 80×40
// (10 bytes per row), white everywhere except the black bar in rows 16–23
// (y 200–207 of the window at y 184). Bit 1 white, bit 0 black, MSB the
// leftmost pixel.
func refWindowImage() []byte {
	var img []byte
	for y := 184; y <= 223; y++ {
		b := byte(0xFF)
		if y >= 200 && y <= 207 {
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

// refBarPage is a white page (bit 1) with one black 80×8 bar at x, y.
func refBarPage(x, y int) []byte {
	frame := bytes.Repeat([]byte{0xFF}, RowBytes*Height)
	for row := y; row < y+8; row++ {
		for b := x / 8; b < (x+80)/8; b++ {
			frame[row*RowBytes+b] = 0x00
		}
	}
	return frame
}

// blackBox is the bounding box of the black pixels in a frame, as
// "x x0–x1 y y0–y1", or "none".
func blackBox(frame []byte) string {
	x0, y0, x1, y1 := Width, Height, -1, -1
	for y := range Height {
		for x := range Width {
			if frame[y*RowBytes+x/8]&(0x80>>(x%8)) == 0 {
				x0, y0, x1, y1 = min(x0, x), min(y0, y), max(x1, x), max(y1, y)
			}
		}
	}
	if x1 < 0 {
		return "none"
	}
	return fmt.Sprintf("x %d–%d y %d–%d", x0, x1, y0, y1)
}

// movedWindow is the byte stream `pattern window` must send after the reset
// to move the bar from x 160–239, y 96–103 (where the last window left it)
// to x 40–119, y 200–207: the partial setup, the old plane as the glass the
// last window left, the new plane as the white page with the moved bar, both
// over the whole glass, then partial mode on for the box that holds both bars
// (x 40–239, y 96–223), the DU tables, 17 A5 and partial mode off.
var movedWindow = []struct {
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
	{0x10, refBarPage(160, 96)},
	{0x13, refBarPage(40, 200)},
	{0x91, nil},
	{0x90, []byte{0x00, 0x28, 0x00, 0xEF, 0x00, 0x60, 0x00, 0xDF, 0x01}},
	{0x20, duTable(0x14)},
	{0x21, duTable(0x14)},
	{0x22, duTable(0x94)},
	{0x23, duTable(0x54)},
	{0x24, duTable(0x14)},
	{0x17, []byte{0xA5}},
	{0x92, nil},
}

// TestWindowMovesTheBar: the fast window draws the bar at
// FillRectangle(40, 200, 80, 8) and whitens the old bar, in one partial
// refresh whose low time is the answer.
func TestWindowMovesTheBar(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.lowAfter = map[byte]int{0x17: 558}
	lowMs, err := d.Window()
	if err != nil {
		t.Fatal(err)
	}
	if len(w.data) > 10 {
		if got := blackBox(w.data[10]); got != "x 40–119 y 200–207" {
			t.Fatalf("new plane bar at %s, want x 40–119 y 200–207", got)
		}
		if got := blackBox(w.data[9]); got != "x 160–239 y 96–103" {
			t.Fatalf("old plane bar at %s, want the last window's x 160–239 y 96–103", got)
		}
	}
	if lowMs != 558 {
		t.Fatalf("answered low %d ms, want the fast window's 558", lowMs)
	}
	if len(w.cmds) != len(movedWindow) {
		t.Fatalf("commands % X, want the moved window (%d commands)", w.cmds, len(movedWindow))
	}
	for i, c := range movedWindow {
		if w.cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.cmds[i], c.cmd, w.cmds)
		}
		if !bytes.Equal(w.data[i], c.data) {
			t.Fatalf("command %d %#02x data % X, want % X", i, c.cmd, head(w.data[i]), head(c.data))
		}
	}
}

// head is the first 16 bytes of b, for failure messages.
func head(b []byte) []byte { return b[:min(len(b), 16)] }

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
