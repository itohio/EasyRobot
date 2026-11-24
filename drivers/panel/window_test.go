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

// TestPatternMarchIsACommand: "pattern march" must reach the firmware as a
// command; a line Parse does not know is ignored and steps nothing.
func TestPatternMarchIsACommand(t *testing.T) {
	var r LineReader
	if got := feed(&r, "pattern march\r\n"); len(got) != 1 || got[0] == CommandNone {
		t.Fatalf("\"pattern march\" parsed as %v: it is ignored and does not step the bar", got)
	}
}

// marchStep is the byte stream of one `pattern march` step after the reset:
// the partial setup, the old plane as the page with the bar it clears, the
// new plane as the page with the bar it draws, both over the whole glass,
// then partial mode on for the box x x0–x1, y 200–207, the DU tables, 17 A5
// and partial mode off.
func marchStep(from, to int, ptl []byte) []struct {
	cmd  byte
	data []byte
} {
	return []struct {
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
		{0x10, refBarPage(from, 200)},
		{0x13, refBarPage(to, 200)},
		{0x91, nil},
		{0x90, ptl},
		{0x20, duTable(0x14)},
		{0x21, duTable(0x14)},
		{0x22, duTable(0x94)},
		{0x23, duTable(0x54)},
		{0x24, duTable(0x14)},
		{0x17, []byte{0xA5}},
		{0x92, nil},
	}
}

// TestPatternMarchStepsTheBar: the first cycle moves the bar from x 40 (on
// the glass) to 160, 280 and back to 40, each step one fast partial over the
// two bars; the answer carries the slowest step and the count; the next step
// goes on to 160.
func TestPatternMarchStepsTheBar(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	lows := []int{558, 731, 602, 559}
	step := 0
	lines := boot.Lines
	boot.Lines = func() {
		w.lowAfter = map[byte]int{0x17: lows[step]}
		step++
		lines()
	}
	var c PartialCounter
	var m March
	w.cmds, w.data = nil, nil
	var buf [64]byte
	if got := string(AppendMarch(buf[:0], m.Cycle(&c, boot, d))); got != "ok march low_ms=731 count=3\n" {
		t.Fatalf("first cycle answered %q, want \"ok march low_ms=731 count=3\\n\"", got)
	}
	if r := m.Step(&c, boot, d); r.Err != nil || r.LowMs != 559 || r.Count != 4 {
		t.Fatalf("fourth step = %+v, want low 559 count 4", r)
	}
	want := [][]struct {
		cmd  byte
		data []byte
	}{
		marchStep(40, 160, []byte{0x00, 0x28, 0x00, 0xEF, 0x00, 0xC8, 0x00, 0xCF, 0x01}),
		marchStep(160, 280, []byte{0x00, 0xA0, 0x01, 0x67, 0x00, 0xC8, 0x00, 0xCF, 0x01}),
		marchStep(280, 40, []byte{0x00, 0x28, 0x01, 0x67, 0x00, 0xC8, 0x00, 0xCF, 0x01}),
		marchStep(40, 160, []byte{0x00, 0x28, 0x00, 0xEF, 0x00, 0xC8, 0x00, 0xCF, 0x01}),
	}
	if len(w.cmds) != 4*20 {
		t.Fatalf("commands % X, want four steps of 20", w.cmds)
	}
	for s, cmds := range want {
		for i, c := range cmds {
			k := s*20 + i
			if w.cmds[k] != c.cmd {
				t.Fatalf("step %d command %d = %#02x, want %#02x", s+1, i, w.cmds[k], c.cmd)
			}
			if !bytes.Equal(w.data[k], c.data) {
				t.Fatalf("step %d command %#02x data % X, want % X (old bar %s, new bar %s)", s+1, c.cmd,
					head(w.data[k]), head(c.data), blackBox(w.data[s*20+9]), blackBox(w.data[s*20+10]))
			}
		}
	}
}

// TestPatternMarchStopsOnBusy: a step whose refresh never pulls BUSY low ends
// the cycle with err busy, leaves the count, and leaves the bar where it was.
func TestPatternMarchStopsOnBusy(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	step := 0
	lines := boot.Lines
	boot.Lines = func() {
		w.lowAfter = activeLow
		if step == 1 {
			w.lowAfter = noRefresh
		}
		step++
		lines()
	}
	var c PartialCounter
	var m March
	var buf [64]byte
	if got := string(AppendMarch(buf[:0], m.Cycle(&c, boot, d))); got != "err busy low_ms=0 count=1\n" {
		t.Fatalf("answered %q, want \"err busy low_ms=0 count=1\\n\"", got)
	}
	if step != 2 {
		t.Fatalf("ran %d steps, want 2 (stop at the failed one)", step)
	}
	w.cmds, w.data = nil, nil
	w.lowAfter = activeLow
	boot.Lines = lines
	m.Step(&c, boot, d)
	if got := blackBox(w.data[9]); got != "x 160–239 y 200–207" {
		t.Fatalf("next step clears the bar at %s, want x 160–239 y 200–207", got)
	}
}
