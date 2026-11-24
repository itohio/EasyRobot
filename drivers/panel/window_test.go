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

// windowUpdate is the byte stream `pattern window` must send after the
// reset: the partial setup, the window address, the 400 image bytes, the DU
// tables and the auto sequence. No deep sleep, no GC tables, no 0x12.
var windowUpdate = []struct {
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
	{0x44, []byte{0x14, 0x1D}},
	{0x45, []byte{0x50, 0x00, 0x77, 0x00}},
	{0x4E, []byte{0x14}},
	{0x4F, []byte{0x50, 0x00}},
	{0x13, refWindowImage()},
	{0x20, duTable(0x14)},
	{0x21, duTable(0x14)},
	{0x22, duTable(0x94)},
	{0x23, duTable(0x54)},
	{0x24, duTable(0x14)},
	{0x17, []byte{0xA5}},
}

func TestWindowImageIsTheRectangle(t *testing.T) {
	img := WindowImage()
	if !bytes.Equal(img[:], refWindowImage()) {
		t.Fatalf("window image\n% X\nwant\n% X", img[:], refWindowImage())
	}
}

func TestWindowSequence(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.lowAfter = activeLow
	lowMs, err := d.Window()
	if err != nil {
		t.Fatal(err)
	}
	if lowMs != 3000 {
		t.Fatalf("refresh low for %d ms, want 3000", lowMs)
	}
	if len(w.cmds) != len(windowUpdate) {
		t.Fatalf("commands % X, want %d window commands", w.cmds, len(windowUpdate))
	}
	for i, c := range windowUpdate {
		if w.cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.cmds[i], c.cmd, w.cmds)
		}
		if !bytes.Equal(w.data[i], c.data) {
			t.Fatalf("command %#02x data % X, want % X", c.cmd, w.data[i], c.data)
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

// TestPatternWindowCount: an ok window adds one to the partial count, err
// busy leaves it, and the count it raises still makes the next
// `pattern partial` the full update once it has reached 4 or more.
func TestPatternWindowCount(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	steps := []struct {
		window, ok bool
		want       string
	}{
		{true, true, "ok window low_ms=3000 count=1\n"},
		{true, false, "err busy low_ms=0 count=1\n"},
		{false, true, "ok partial low_ms=3000 count=2\n"},
		{true, true, "ok window low_ms=3000 count=3\n"},
		{true, true, "ok window low_ms=3000 count=4\n"},
		{true, true, "ok window low_ms=3000 count=5\n"},
		{false, true, "ok full low_ms=3000 count=0\n"},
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
