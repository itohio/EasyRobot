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

// windowBase is the clean base `pattern window` lays down first, in the same
// power session: the full-update setup, an all-white old and new plane, the
// GC tables and the auto sequence. No deep sleep follows it.
var windowBase = []struct {
	cmd  byte
	data []byte
}{
	{0x00, []byte{0x3F, 0x4D}},
	{0x01, []byte{0x03, 0x10, 0x3F, 0x3F, 0x03}},
	{0x06, []byte{0x96, 0x96, 0x29}},
	{0x30, []byte{0x09}},
	{0x61, []byte{0x01, 0x90, 0x01, 0x2C}},
	{0x82, []byte{0x05}},
	{0x50, []byte{0x97}},
	{0x60, []byte{0x22}},
	{0xE3, []byte{0x88}},
	{0x10, bytes.Repeat([]byte{0xFF}, 15000)},
	{0x13, bytes.Repeat([]byte{0xFF}, 15000)},
	{0x20, gcTable(0x14, 0x14)},
	{0x21, gcTable(0x54, 0x94)},
	{0x22, gcTable(0x54, 0x94)},
	{0x23, gcTable(0x94, 0x54)},
	{0x24, gcTable(0x94, 0x54)},
	{0x17, []byte{0xA5}},
}

// windowUpdate is the window's own partial update, sent after the base: the
// partial setup, the window address, the 400 image bytes, the DU tables and
// the auto sequence. No deep sleep, no 0x12.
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

// pulsesPerAutoSequence makes BUSY active low for lows[i] reads after the
// i-th 0x17 the wire sees, and high otherwise.
func pulsesPerAutoSequence(w *wire, lows ...int) func() bool {
	seen, left, done := 0, 0, 0
	return func() bool {
		if done > len(w.cmds) {
			done = 0
		}
		for _, c := range w.cmds[done:] {
			if c == cmdAutoSequence {
				left = 0
				if seen < len(lows) {
					left = lows[seen]
				}
				seen++
			}
		}
		done = len(w.cmds)
		if left > 0 {
			left--
			return false
		}
		return true
	}
}

// TestWindowStartsFromCleanBase: `pattern window` first lays an all-white
// full update over both planes, then, in the same power session, the window's
// partial update; the answer's low time is the window's, not the base's.
func TestWindowStartsFromCleanBase(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.busyFn = pulsesPerAutoSequence(w, 1150, 558)
	lowMs, err := d.Window()
	if err != nil {
		t.Fatal(err)
	}
	if lowMs != 558 {
		t.Fatalf("answered low %d ms, want the window's 558", lowMs)
	}
	want := append(windowBase[:len(windowBase):len(windowBase)], windowUpdate...)
	if len(w.cmds) != len(want) {
		t.Fatalf("commands % X, want %d (clean base, then the window)", w.cmds, len(want))
	}
	for i, c := range want {
		if w.cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.cmds[i], c.cmd, w.cmds)
		}
		if !bytes.Equal(w.data[i], c.data) {
			t.Fatalf("command %d %#02x data differs (%d bytes, want %d)", i, c.cmd, len(w.data[i]), len(c.data))
		}
	}
}

func TestWindowStopsWhenTheBaseFails(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.busyFn = pulsesPerAutoSequence(w) // no auto sequence pulls BUSY low
	if _, err := d.Window(); err == nil {
		t.Fatal("window answered ok although the base never refreshed")
	}
	if got := w.cmds[len(w.cmds)-1]; got != cmdAutoSequence || len(w.cmds) != len(windowBase) {
		t.Fatalf("commands % X, want only the base", w.cmds)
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

// TestPatternWindowCount: an ok window runs a full base and its own partial,
// so it leaves the count at 1; err busy leaves the count; partial updates
// after a window count on from 1, and the full update still comes once the
// count has reached 4.
func TestPatternWindowCount(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	steps := []struct {
		window, ok bool
		want       string
	}{
		{false, true, "ok partial low_ms=3000 count=1\n"},
		{false, true, "ok partial low_ms=3000 count=2\n"},
		{true, true, "ok window low_ms=3000 count=1\n"},
		{true, false, "err busy low_ms=0 count=1\n"},
		{false, true, "ok partial low_ms=3000 count=2\n"},
		{false, true, "ok partial low_ms=3000 count=3\n"},
		{false, true, "ok partial low_ms=3000 count=4\n"},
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
