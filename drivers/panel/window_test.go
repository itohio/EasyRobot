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

// TestWindowIsOneCleanFullUpdate: the last (and only) update `pattern window`
// sends is one full update with both planes written: an all-white old plane
// and the white page with the window as the new plane, the GC tables, 17 A5
// and deep sleep. No white base followed by a DU window.
func TestWindowIsOneCleanFullUpdate(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.lowAfter = activeLow
	lowMs, err := d.Window()
	if err != nil {
		t.Fatal(err)
	}
	if lowMs != 3000 {
		t.Fatalf("refresh low for %d ms, want 3000", lowMs)
	}
	if !bytes.Equal(w.cmds, fullUpdateCmds()) {
		t.Fatalf("commands % X, want one full update % X", w.cmds, fullUpdateCmds())
	}
	checkWhiteFrame(t, w.data[9])
	if !bytes.Equal(w.data[10], refWindowFrame()) {
		t.Fatal("new plane is not the white page with the window")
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

// TestPatternWindowCount: an ok window is a full update, so the count goes
// to 0; err busy leaves the count; partial updates count on from there, and
// the full update still comes once the count has reached 4.
func TestPatternWindowCount(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	var c PartialCounter
	steps := []struct {
		window, ok bool
		want       string
	}{
		{false, true, "ok partial low_ms=3000 count=1\n"},
		{false, true, "ok partial low_ms=3000 count=2\n"},
		{true, true, "ok window low_ms=3000 count=0\n"},
		{false, true, "ok partial low_ms=3000 count=1\n"},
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
