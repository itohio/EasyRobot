package bringup

import (
	"bytes"
	"fmt"
	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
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
	frame := bytes.Repeat([]byte{0xFF}, uc8179.RowBytes*uc8179.Height)
	for row := y; row < y+8; row++ {
		for b := x / 8; b < (x+80)/8; b++ {
			frame[row*uc8179.RowBytes+b] = 0x00
		}
	}
	return frame
}

// blackBox is the bounding box of the black pixels in a frame, as
// "x x0–x1 y y0–y1", or "none".
func blackBox(frame []byte) string {
	x0, y0, x1, y1 := uc8179.Width, uc8179.Height, -1, -1
	for y := range uc8179.Height {
		for x := range uc8179.Width {
			if frame[y*uc8179.RowBytes+x/8]&(0x80>>(x%8)) == 0 {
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
	w.LowAfter = map[byte]int{0x17: 558}
	lowMs, err := Window(d)
	if err != nil {
		t.Fatal(err)
	}
	if len(w.Data) > 10 {
		if got := blackBox(w.Data[10]); got != "x 40–119 y 200–207" {
			t.Fatalf("new plane bar at %s, want x 40–119 y 200–207", got)
		}
		if got := blackBox(w.Data[9]); got != "x 160–239 y 96–103" {
			t.Fatalf("old plane bar at %s, want the last window's x 160–239 y 96–103", got)
		}
	}
	if lowMs != 558 {
		t.Fatalf("answered low %d ms, want the fast window's 558", lowMs)
	}
	if len(w.Cmds) != len(movedWindow) {
		t.Fatalf("commands % X, want the moved window (%d commands)", w.Cmds, len(movedWindow))
	}
	for i, c := range movedWindow {
		if w.Cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.Cmds[i], c.cmd, w.Cmds)
		}
		if !bytes.Equal(w.Data[i], c.data) {
			t.Fatalf("command %d %#02x data % X, want % X", i, c.cmd, head(w.Data[i]), head(c.data))
		}
	}
}

// head is the first 16 bytes of b, for failure messages.
func head(b []byte) []byte { return b[:min(len(b), 16)] }

// windowCall runs one `pattern window` call with a refresh that works (ok)
// or never pulls BUSY low, and returns its answer.
func windowCall(c *PartialCounter, boot uc8179.Boot, d *uc8179.Device, w *wire, ok bool) string {
	w.LowAfter = noRefresh
	if ok {
		w.LowAfter = activeLow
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
		w.Cmds, w.Data = nil, nil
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
	var r panel.LineReader
	if got := feed(&r, "pattern window\r\n"); len(got) != 1 || got[0] != panel.CommandWindow {
		t.Fatalf("got %v, want [panel.CommandWindow]", got)
	}
}

// TestPatternMarchIsACommand: "pattern march" must reach the firmware as a
// command; a line panel.Parse does not know is ignored and steps nothing.
func TestPatternMarchIsACommand(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "pattern march\r\n"); len(got) != 1 || got[0] == panel.CommandNone {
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
		w.LowAfter = map[byte]int{0x17: lows[step]}
		step++
		lines()
	}
	var c PartialCounter
	var m March
	w.Cmds, w.Data = nil, nil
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
	if len(w.Cmds) != 4*20 {
		t.Fatalf("commands % X, want four steps of 20", w.Cmds)
	}
	for s, cmds := range want {
		for i, c := range cmds {
			k := s*20 + i
			if w.Cmds[k] != c.cmd {
				t.Fatalf("step %d command %d = %#02x, want %#02x", s+1, i, w.Cmds[k], c.cmd)
			}
			if !bytes.Equal(w.Data[k], c.data) {
				t.Fatalf("step %d command %#02x data % X, want % X (old bar %s, new bar %s)", s+1, c.cmd,
					head(w.Data[k]), head(c.data), blackBox(w.Data[s*20+9]), blackBox(w.Data[s*20+10]))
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
		w.LowAfter = activeLow
		if step == 1 {
			w.LowAfter = noRefresh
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
	w.Cmds, w.Data = nil, nil
	w.LowAfter = activeLow
	boot.Lines = lines
	m.Step(&c, boot, d)
	if got := blackBox(w.Data[9]); got != "x 160–239 y 200–207" {
		t.Fatalf("next step clears the bar at %s, want x 160–239 y 200–207", got)
	}
}

// TestPatternPathIsACommand: "pattern path" must reach the firmware as a
// command; a line panel.Parse does not know is ignored and moves nothing.
func TestPatternPathIsACommand(t *testing.T) {
	var r panel.LineReader
	if got := feed(&r, "pattern path\r\n"); len(got) != 1 || got[0] == panel.CommandNone {
		t.Fatalf("\"pattern path\" parsed as %v: it is ignored and does not move one mark by 16 across and 12 down", got)
	}
}

// refMarkPage is a white page (bit 1) with the black 40×24 mark at x, y,
// set pixel by pixel (x need not be a multiple of 8).
func refMarkPage(x, y int) []byte {
	frame := bytes.Repeat([]byte{0xFF}, uc8179.RowBytes*uc8179.Height)
	for row := y; row < y+24; row++ {
		for px := x; px < x+40; px++ {
			frame[row*uc8179.RowBytes+px/8] &^= 0x80 >> (px % 8)
		}
	}
	return frame
}

// inverted is the frame with every pixel flipped.
func inverted(frame []byte) []byte {
	out := make([]byte, len(frame))
	for i, b := range frame {
		out[i] = ^b
	}
	return out
}

// shortDU is one step table: the vendor DU table with its phase cut to 3
// frames, same level (00 GND, 01 VDH, 10 VDL).
func shortDU(level byte) []byte {
	return duTable(level<<6 | 3)
}

// clearDU is the clearing table (0x22, black to white): level VDL, 12 frames.
func clearDU() []byte {
	return duTable(2<<6 | 12)
}

type cmdData = struct {
	cmd  byte
	data []byte
}

// slideOpening is the byte stream of the `pattern path` opening clear after
// the reset: the partial setup, an old plane that is the new page inverted
// (so every pixel is driven to its target whatever the glass shows), the new
// plane as the white page with the mark at (40, 40), partial mode on over the
// whole glass, the vendor DU tables, power on (04), refresh (12) and partial
// mode off. No power off: the controller stays powered for the steps.
func slideOpening() []cmdData {
	s := fastUpdate(inverted(refMarkPage(40, 40)), refMarkPage(40, 40), ptl(0, 399, 0, 299))
	return append(s[:18:18], cmdData{0x04, nil}, cmdData{0x12, nil}, cmdData{0x92, nil})
}

// slideStep is the byte stream of one step on the powered controller: no
// reset, no setup, no power on or off; the old plane with the mark it clears,
// the new plane with the mark it draws, partial mode on over the whole glass,
// the DU tables (3 frames, the clearing table 12), refresh (12) and partial
// mode off.
func slideStep(fx, fy, tx, ty int) []cmdData {
	return []cmdData{
		{0x10, refMarkPage(fx, fy)},
		{0x13, refMarkPage(tx, ty)},
		{0x91, nil},
		{0x90, ptl(0, 399, 0, 299)},
		{0x20, shortDU(0)},
		{0x21, shortDU(0)},
		{0x22, clearDU()},
		{0x23, shortDU(1)},
		{0x24, shortDU(0)},
		{0x12, nil},
		{0x92, nil},
	}
}

// TestPathKeepsPowerAndSlides: `pattern path` powers the controller up once,
// clears the whole glass to the mark at (40, 40), and then steps the mark 1
// across and 1 down with the controller kept powered: no power-up, no power
// off and no auto sequence on a step, only a 3-frame DU refresh over the two
// marks. The answer carries the slowest of the four steps (not the opening)
// and count 4.
func TestPathKeepsPowerAndSlides(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	powerUps := 0
	lines := boot.Lines
	boot.Lines = func() { powerUps++; lines() }
	refreshLows := []int{395, 150, 181, 160, 170, 175}
	spi := d.SPI
	d.SPI = epdtest.TxHook{SPI: spi, Before: func() {
		n := bytes.Count(w.Cmds, []byte{0x12})
		w.LowAfter = map[byte]int{0x04: 300, 0x17: 559, 0x12: refreshLows[min(n, len(refreshLows)-1)]}
	}}
	var c PartialCounter
	var p Path
	w.Cmds, w.Data = nil, nil
	var buf [64]byte
	answer := string(AppendPath(buf[:0], p.Run(&c, boot, d)))
	firstMove := "none"
	if news := cmdIndexes(w.Cmds, 0x13); len(news) > 1 {
		firstMove = blackBox(w.Data[news[1]])
	}
	if powerUps != 1 || firstMove != "x 41–80 y 41–64" {
		t.Fatalf("%d power-ups for the opening and four steps (want 1: a step keeps the controller powered); "+
			"step 1 draws the mark at %s (want x 41–80 y 41–64: 1 across, 1 down)", powerUps, firstMove)
	}
	if answer != "ok path low_ms=181 count=4\n" {
		t.Fatalf("answered %q, want \"ok path low_ms=181 count=4\\n\"", answer)
	}
	if r := p.Step(&c, d); r.Err != nil || r.LowMs != 175 || r.Count != 5 || powerUps != 1 {
		t.Fatalf("fifth step = %+v after %d power-ups, want low 175 count 5 and still 1 power-up", r, powerUps)
	}
	want := slideOpening()
	for _, m := range [][4]int{{40, 40, 41, 41}, {41, 41, 42, 42}, {42, 42, 43, 43}, {43, 43, 44, 44}, {44, 44, 45, 45}} {
		want = append(want, slideStep(m[0], m[1], m[2], m[3])...)
	}
	if len(w.Cmds) != len(want) {
		t.Fatalf("commands % X, want % X", w.Cmds, func() (c []byte) {
			for _, x := range want {
				c = append(c, x.cmd)
			}
			return
		}())
	}
	for i, c := range want {
		if w.Cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.Cmds[i], c.cmd, w.Cmds)
		}
		if !bytes.Equal(w.Data[i], c.data) {
			t.Fatalf("command %d %#02x data % X, want % X", i, c.cmd, head(w.Data[i]), head(c.data))
		}
	}
}

// ptl is the 0x90 window x0–x1, y0–y1 (start low 3 bits zero, end set), 01.
func ptl(x0, x1, y0, y1 int) []byte {
	return []byte{byte(x0 >> 8), byte(x0) & 0xF8, byte(x1 >> 8), byte(x1) | 0x07,
		byte(y0 >> 8), byte(y0), byte(y1 >> 8), byte(y1), 0x01}
}

// fastUpdate is the byte stream of one fast partial after the reset: the
// partial setup, the old and new planes over the whole glass, partial mode on
// for the window, the DU tables, 17 A5 and partial mode off.
func fastUpdate(old, new, window []byte) []struct {
	cmd  byte
	data []byte
} {
	s := marchStep(40, 40, window)
	s[9].data, s[10].data = old, new
	return s
}

// cmdIndexes are the positions of cmd in cmds.
func cmdIndexes(cmds []byte, cmd byte) []int {
	var at []int
	for i, c := range cmds {
		if c == cmd {
			at = append(at, i)
		}
	}
	return at
}

// TestPathReversesAtTheEdges: the mark's position stays in x 40–320 and
// y 40–240; an axis whose next step would leave that range reverses, so x
// runs 40, 41, … 320, 319, … 40, 41 and y 40, 41, … 240, 239, … 40, 41.
func TestPathReversesAtTheEdges(t *testing.T) {
	x, y := int16(40), int16(40)
	dx, dy := int16(pathDX), int16(pathDY)
	var xs, ys []int16
	for range 561 {
		x, y, dx, dy = pathNext(x, y, dx, dy)
		xs, ys = append(xs, x), append(ys, y)
		if x < 40 || x > 320 || y < 40 || y > 240 {
			t.Fatalf("mark at %d,%d, outside x 40–320, y 40–240", x, y)
		}
	}
	if xs[0] != 41 || xs[279] != 320 || xs[280] != 319 || xs[559] != 40 || xs[560] != 41 {
		t.Fatalf("x path step1=%d step280=%d step281=%d step560=%d step561=%d, want 41, 320, 319, 40, 41",
			xs[0], xs[279], xs[280], xs[559], xs[560])
	}
	if ys[0] != 41 || ys[199] != 240 || ys[200] != 239 || ys[399] != 40 || ys[400] != 41 {
		t.Fatalf("y path step1=%d step200=%d step201=%d step400=%d step401=%d, want 41, 240, 239, 40, 41",
			ys[0], ys[199], ys[200], ys[399], ys[400])
	}
}

// TestPathStopsOnBusyAndPowersOff: a step whose refresh never pulls BUSY low
// ends the run with err busy and leaves the mark and the count; Stop then
// turns the supplies off (02) once, and a second Stop sends nothing.
func TestPathStopsOnBusyAndPowersOff(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	spi := d.SPI
	d.SPI = epdtest.TxHook{SPI: spi, Before: func() {
		w.LowAfter = map[byte]int{0x04: 300, 0x12: 180, 0x02: 50}
		if bytes.Count(w.Cmds, []byte{0x12}) == 2 {
			delete(w.LowAfter, 0x12)
		}
	}}
	var c PartialCounter
	var p Path
	var buf [64]byte
	if got := string(AppendPath(buf[:0], p.Run(&c, boot, d))); got != "err busy low_ms=0 count=1\n" {
		t.Fatalf("answered %q, want \"err busy low_ms=0 count=1\\n\"", got)
	}
	w.Cmds, w.Data = nil, nil
	p.Step(&c, d)
	if got := blackBox(w.Data[0]); got != "x 41–80 y 41–64" {
		t.Fatalf("next step clears the mark at %s, want x 41–80 y 41–64", got)
	}
	w.Cmds, w.Data = nil, nil
	p.Stop(d)
	p.Stop(d)
	if !bytes.Equal(w.Cmds, []byte{0x02}) {
		t.Fatalf("two stops sent % X, want one 02", w.Cmds)
	}
}

// TestPathClearingTableDrivesTwelveFrames: a cleared pixel has old bit 0 (black)
// and new bit 1 (white), which is the black-to-white table on 0x22; only that
// table drives 12 frames (level VDL, phase byte 0x8C). The black drive (0x23,
// white to black, VDH) and the three tables that drive no pixel stay at 3.
func TestPathClearingTableDrivesTwelveFrames(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.LowAfter = map[byte]int{0x04: 300, 0x12: 150}
	var c PartialCounter
	var p Path
	w.Cmds, w.Data = nil, nil
	if r := p.Run(&c, boot, d); r.Err != nil {
		t.Fatalf("run failed: %+v", r)
	}
	want := map[byte]byte{0x20: 0x03, 0x21: 0x03, 0x22: 0x8C, 0x23: 0x43, 0x24: 0x03}
	for cmd, phase := range want {
		at := cmdIndexes(w.Cmds, cmd)
		if len(at) != 1+pathSteps {
			t.Fatalf("table %#02x written %d times, want %d (the opening and %d steps)", cmd, len(at), 1+pathSteps, pathSteps)
		}
		for n, i := range at[1:] {
			if got := w.Data[i][1]; got != phase {
				t.Errorf("step %d table %#02x phase byte %#02x (%d frames), want %#02x (%d frames)",
					n+1, cmd, got, got&0x3F, phase, phase&0x3F)
			}
		}
	}
}

// windowBoxes are the data of every 0x90 command sent so far.
func windowBoxes(w *wire) [][]byte {
	var boxes [][]byte
	for _, i := range cmdIndexes(w.Cmds, 0x90) {
		boxes = append(boxes, w.Data[i])
	}
	return boxes
}

// TestPathStepsUseTheWholeGlassWindow: every `pattern path` step's 90 box is
// x 0–399, y 0–299 (the box the opening clear sends), not the box around the
// two marks; `pattern march` and `pattern window` keep their own boxes.
func TestPathStepsUseTheWholeGlassWindow(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.LowAfter = map[byte]int{0x04: 300, 0x12: 150, 0x17: 559}
	var c PartialCounter
	var p Path
	w.Cmds, w.Data = nil, nil
	if r := p.Run(&c, boot, d); r.Err != nil {
		t.Fatalf("path failed: %+v", r)
	}
	whole := ptl(0, 399, 0, 299)
	boxes := windowBoxes(w)
	if len(boxes) != 1+pathSteps {
		t.Fatalf("%d 90 commands, want %d (the opening and %d steps)", len(boxes), 1+pathSteps, pathSteps)
	}
	for i, b := range boxes {
		if !bytes.Equal(b, whole) {
			t.Fatalf("path update %d (0 is the opening) 90 box % X, want % X (x 0–399, y 0–299)", i, b, whole)
		}
	}
	w.Cmds, w.Data = nil, nil
	var m March
	if r := m.Cycle(&c, boot, d); r.Err != nil {
		t.Fatalf("march failed: %+v", r)
	}
	wantMarch := [][]byte{
		{0x00, 0x28, 0x00, 0xEF, 0x00, 0xC8, 0x00, 0xCF, 0x01},
		{0x00, 0xA0, 0x01, 0x67, 0x00, 0xC8, 0x00, 0xCF, 0x01},
		{0x00, 0x28, 0x01, 0x67, 0x00, 0xC8, 0x00, 0xCF, 0x01},
	}
	got := windowBoxes(w)
	if len(got) != len(wantMarch) {
		t.Fatalf("march sent %d 90 boxes, want %d", len(got), len(wantMarch))
	}
	for i := range got {
		if !bytes.Equal(got[i], wantMarch[i]) {
			t.Fatalf("march box %d % X, want % X", i, got[i], wantMarch[i])
		}
	}
	w.Cmds, w.Data = nil, nil
	windowCall(&c, boot, d, w, true)
	if got, want := windowBoxes(w), [][]byte{{0x00, 0x28, 0x00, 0xEF, 0x00, 0x60, 0x00, 0xDF, 0x01}}; len(got) != 1 || !bytes.Equal(got[0], want[0]) {
		t.Fatalf("window boxes % X, want % X", got, want)
	}
}
