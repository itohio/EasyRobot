package uc8179

import (
	"bytes"
	"testing"
)

// boxes returns a row callback for a white glass with a black w×h box at x, y.
func boxRows(x, y, w, h int) func(row int, dst []byte) {
	return func(row int, dst []byte) {
		whiteRow(row, dst)
		if row < y || row >= y+h {
			return
		}
		for px := x; px < x+w; px++ {
			dst[px/8] &^= 0x80 >> (px % 8)
		}
	}
}

// bothRows draws two boxes at once.
func bothRows(a, b func(int, []byte)) func(int, []byte) {
	var tmp [RowBytes]byte
	return func(row int, dst []byte) {
		a(row, dst)
		b(row, tmp[:])
		for i := range dst {
			dst[i] &= tmp[i]
		}
	}
}

// windowStream is the commands of a window-only update on a powered controller:
// partial mode on, the window, the two window planes, the five tables, the
// refresh, partial mode off.
var windowStream = []byte{0x91, 0x90, 0x10, 0x13, 0x20, 0x21, 0x22, 0x23, 0x24, 0x12, 0x92}

func idxOf(t *testing.T, cmds []byte, c byte) int {
	t.Helper()
	for i, x := range cmds {
		if x == c {
			return i
		}
	}
	t.Fatalf("no command %#x in % X", c, cmds)
	return -1
}

// poweredUpdater powers the controller up with a first changed update (whole
// glass: the RAM is unknown) and clears the recorder.
func poweredUpdater(t *testing.T, mb *modelBoard, old, new func(int, []byte)) *FastUpdater {
	t.Helper()
	mb.w.lowAfter[0x04], mb.w.lowAfter[0x12] = 300, 297
	u := &FastUpdater{}
	if _, err := u.UpdateChanged(mb.boot, mb.d, old, new); err != nil {
		t.Fatal(err)
	}
	mb.w.cmds, mb.w.data = nil, nil
	return u
}

// TestUpdateChangedSendsOnlyTheChangedBox: the byte counts of the two planes
// for a 40×24 mark (5 byte columns, 24 rows, 120 B a plane), the same mark on
// a byte boundary plus 4 px (6 columns, 144 B), an 80×40 box (10×40, 400 B) and
// a change everywhere (15,000 B). The window 0x90 is the box, byte aligned.
func TestUpdateChangedSendsOnlyTheChangedBox(t *testing.T) {
	blank := boxRows(0, 0, 0, 0)
	for _, c := range []struct {
		name       string
		x, y, w, h int
		plane      int
		ptl        []byte
	}{
		{"40×24 mark", 40, 100, 40, 24, 5 * 24, []byte{0x00, 0x28, 0x00, 0x4F, 0x00, 100, 0x00, 123, 0x01}},
		{"40×24 mark off the byte boundary", 44, 100, 40, 24, 6 * 24, []byte{0x00, 0x28, 0x00, 0x57, 0x00, 100, 0x00, 123, 0x01}},
		{"80×40 box", 120, 60, 80, 40, 10 * 40, []byte{0x00, 0x78, 0x00, 0xC7, 0x00, 60, 0x00, 99, 0x01}},
	} {
		mb := newModelBoard(t)
		// power-up and one change of the very box, so the window is the box
		u := poweredUpdater(t, mb, blank, boxRows(c.x, c.y, c.w, c.h))
		low, err := u.UpdateChanged(mb.boot, mb.d, boxRows(c.x, c.y, c.w, c.h), blank)
		if err != nil || low != mb.m.refreshMs() || low != 281 {
			t.Fatalf("%s: UpdateChanged = %d, %v", c.name, low, err)
		}
		if !bytes.Equal(mb.w.cmds, windowStream) {
			t.Fatalf("%s: commands % X, want % X", c.name, mb.w.cmds, windowStream)
		}
		oldP, newP := mb.w.data[idxOf(t, mb.w.cmds, 0x10)], mb.w.data[idxOf(t, mb.w.cmds, 0x13)]
		if len(oldP) != c.plane || len(newP) != c.plane {
			t.Fatalf("%s: planes %d and %d bytes, want %d each", c.name, len(oldP), len(newP), c.plane)
		}
		if got := mb.w.data[idxOf(t, mb.w.cmds, 0x90)]; !bytes.Equal(got, c.ptl) {
			t.Fatalf("%s: window % X, want % X", c.name, got, c.ptl)
		}
		if bytes.Count(newP, []byte{0xFF}) != len(newP) {
			t.Fatalf("%s: the new plane is not white", c.name)
		}
		if bytes.Count(oldP, []byte{0x00}) < c.w/8*c.h/2 {
			t.Fatalf("%s: the old plane holds too little of the box", c.name)
		}
	}
}

// A change everywhere is the whole-window update, in the order it has always
// been sent: both whole planes first, then partial mode.
func TestUpdateChangedWholeGlassIsTheProvenWholeWindowStream(t *testing.T) {
	mb := newModelBoard(t)
	blank := boxRows(0, 0, 0, 0)
	u := poweredUpdater(t, mb, blank, boxRows(0, 0, Width, 20))
	if _, err := u.UpdateChanged(mb.boot, mb.d, boxRows(0, 0, Width, 20), boxRows(0, 280, Width, 20)); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(mb.w.cmds, stepStream) {
		t.Fatalf("commands % X, want the whole-window step % X", mb.w.cmds, stepStream)
	}
	for _, c := range []byte{0x10, 0x13} {
		if n := len(mb.w.data[idxOf(t, mb.w.cmds, c)]); n != RowBytes*Height {
			t.Fatalf("plane %#x is %d bytes, want %d", c, n, RowBytes*Height)
		}
	}
}

// The first changed update after a power-up writes the whole glass: the RAM is
// unknown, so the window is everything.
func TestUpdateChangedAfterPowerUpWritesTheWholeGlass(t *testing.T) {
	mb := newModelBoard(t)
	mb.w.lowAfter[0x04], mb.w.lowAfter[0x12] = 300, 297
	var u FastUpdater
	if _, err := u.UpdateChanged(mb.boot, mb.d, boxRows(0, 0, 0, 0), boxRows(40, 100, 40, 24)); err != nil {
		t.Fatal(err)
	}
	if n := len(mb.w.data[idxOf(t, mb.w.cmds, 0x13)]); n != RowBytes*Height {
		t.Fatalf("first update wrote %d bytes of the new plane, want the whole %d", n, RowBytes*Height)
	}
}

// The window is the changed box joined with the box the last update changed:
// the controller still holds that update's old and new planes, and rewriting
// that area with the true old and new (equal there) is what stops it driving
// again.
func TestUpdateChangedJoinsTheLastBoxAndCleansIt(t *testing.T) {
	mb := newModelBoard(t)
	blank := boxRows(0, 0, 0, 0)
	a := boxRows(0, 0, 16, 10)     // cols 0–1, rows 0–9
	b := boxRows(320, 200, 16, 10) // cols 40–41, rows 200–209
	u := poweredUpdater(t, mb, blank, a)
	if _, err := u.UpdateChanged(mb.boot, mb.d, a, bothRows(a, b)); err != nil { // b appears; a stays
		t.Fatal(err)
	}
	// change box is b alone; last box was a: window cols 0–41, rows 0–209
	if got, want := mb.w.data[idxOf(t, mb.w.cmds, 0x90)], []byte{0x00, 0x00, 0x01, 0x4F, 0x00, 0, 0x00, 209, 0x01}; !bytes.Equal(got, want) {
		t.Fatalf("window % X, want % X (a joined with b)", got, want)
	}
	oldP, newP := mb.w.data[idxOf(t, mb.w.cmds, 0x10)], mb.w.data[idxOf(t, mb.w.cmds, 0x13)]
	if len(oldP) != 42*210 || len(newP) != 42*210 {
		t.Fatalf("planes %d and %d bytes, want %d", len(oldP), len(newP), 42*210)
	}
	for row := range 10 { // a's area is the same in both planes
		for col := range 2 {
			if oldP[row*42+col] != newP[row*42+col] || oldP[row*42+col] != 0x00 {
				t.Fatalf("a's area differs between the planes at row %d col %d: old %#x new %#x", row, col, oldP[row*42+col], newP[row*42+col])
			}
		}
	}
	// the next update changes a again: window is a joined with b's box (the last one)
	mb.w.cmds, mb.w.data = nil, nil
	if _, err := u.UpdateChanged(mb.boot, mb.d, bothRows(a, b), b); err != nil {
		t.Fatal(err)
	}
	if got, want := mb.w.data[idxOf(t, mb.w.cmds, 0x90)], []byte{0x00, 0x00, 0x01, 0x4F, 0x00, 0, 0x00, 209, 0x01}; !bytes.Equal(got, want) {
		t.Fatalf("window % X, want % X", got, want)
	}
}

func TestUpdateChangedWithNothingChangedSendsNothing(t *testing.T) {
	mb := newModelBoard(t)
	f := boxRows(40, 100, 40, 24)
	u := poweredUpdater(t, mb, boxRows(0, 0, 0, 0), f)
	low, err := u.UpdateChanged(mb.boot, mb.d, f, f)
	if err != nil || low != 0 || len(mb.w.cmds) != 0 {
		t.Fatalf("UpdateChanged of an unchanged frame = %d, %v, commands % X, want 0, nil and none", low, err, mb.w.cmds)
	}
}

// A failed refresh leaves the controller unpowered and the RAM unknown: the
// next update powers up and writes the whole glass.
func TestUpdateChangedAfterAFailureStartsOver(t *testing.T) {
	mb := newModelBoard(t)
	blank, f := boxRows(0, 0, 0, 0), boxRows(40, 100, 40, 24)
	u := poweredUpdater(t, mb, blank, f)
	mb.m.stuck = true // BUSY never pulls low
	if _, err := u.UpdateChanged(mb.boot, mb.d, f, blank); err == nil {
		t.Fatal("no error although BUSY never went low")
	}
	mb.m.stuck, mb.w.cmds, mb.w.data = false, nil, nil
	if _, err := u.UpdateChanged(mb.boot, mb.d, f, blank); err != nil {
		t.Fatal(err)
	}
	if n := len(mb.w.data[idxOf(t, mb.w.cmds, 0x13)]); n != RowBytes*Height || mb.w.cmds[0] != 0x00 {
		t.Fatalf("after a failure the update wrote %d bytes starting with command %#x, want a power-up and the whole glass", n, mb.w.cmds[0])
	}
}

// The updates the demo has always sent are unchanged: Update is the whole
// glass whatever differs, and the next changed update is a whole one too.
func TestUpdateStaysWholeGlassAndMakesTheNextChangedUpdateWhole(t *testing.T) {
	mb := newModelBoard(t)
	blank, f := boxRows(0, 0, 0, 0), boxRows(40, 100, 40, 24)
	mb.w.lowAfter[0x04], mb.w.lowAfter[0x12] = 300, 297
	var u FastUpdater
	if _, err := u.Update(mb.boot, mb.d, blank, f); err != nil {
		t.Fatal(err)
	}
	mb.w.cmds, mb.w.data = nil, nil
	if _, err := u.UpdateChanged(mb.boot, mb.d, f, blank); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(mb.w.cmds, stepStream) {
		t.Fatalf("changed update after Update: commands % X, want the whole-window step", mb.w.cmds)
	}
}

func TestUpdateChangedAllocatesNothing(t *testing.T) {
	d, boot, _ := nullBoard()
	var u FastUpdater
	f, g := boxRows(40, 100, 40, 24), boxRows(60, 150, 40, 24)
	if _, err := u.UpdateChanged(boot, d, f, g); err != nil {
		t.Fatal(err)
	}
	flip := false
	if n := testing.AllocsPerRun(20, func() {
		flip = !flip
		if flip {
			_, _ = u.UpdateChanged(boot, d, g, f)
		} else {
			_, _ = u.UpdateChanged(boot, d, f, g)
		}
	}); n != 0 {
		t.Fatalf("UpdateChanged allocates %v times, want 0", n)
	}
}
