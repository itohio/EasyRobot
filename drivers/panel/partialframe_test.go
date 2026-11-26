package panel

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// planeRow fills row y of a plane that is all white but for one black byte at
// column col in the rows from..to.
func planeRow(col, from, to int) func(y int, dst []byte) {
	return func(y int, dst []byte) {
		whiteRow(y, dst)
		if y >= from && y < to {
			dst[col] = 0
		}
	}
}

// stepStream is the commands of one fast update on a powered controller.
var stepStream = []byte{0x10, 0x13, 0x91, 0x90, 0x20, 0x21, 0x22, 0x23, 0x24, 0x12, 0x92}

// TestFastUpdaterPowersUpOnceThenStepsOnly: the first Update powers the panel
// up from off, sends the partial setup and power on, then the step; the next
// ones send the step alone; Reset makes the next one power up again. The step
// is the e99beb3e one: planes over the whole glass, partial mode over x 0–399
// y 0–299, the 12-frame clearing table (0x22 = 0x8C) and the 3-frame black
// drive (0x23 = 0x43), refresh, partial mode off.
func TestFastUpdaterPowersUpOnceThenStepsOnly(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	powerUps := 0
	lines := boot.Lines
	boot.Lines = func() { powerUps++; lines() }
	w.lowAfter = map[byte]int{0x04: 300, 0x12: 297}
	var u FastUpdater
	w.cmds, w.data = nil, nil
	low, err := u.Update(boot, d, planeRow(3, 0, 300), planeRow(4, 100, 110))
	if err != nil || low != 297 || powerUps != 1 {
		t.Fatalf("first Update = %d, %v after %d power-ups, want 297, nil, 1", low, err, powerUps)
	}
	first := append([]byte{0x00, 0x01, 0x06, 0x30, 0x61, 0x82, 0x50, 0x60, 0xE3, 0x04}, stepStream...)
	if !bytes.Equal(w.cmds, first) {
		t.Fatalf("first Update commands % X, want % X", w.cmds, first)
	}
	idx := func(c byte) int {
		for i, x := range w.cmds {
			if x == c {
				return i
			}
		}
		t.Fatalf("no command %#x", c)
		return -1
	}
	if got := w.data[idx(0x10)]; len(got) != RowBytes*Height || got[3] != 0 || got[4] != 0xFF {
		t.Fatalf("old plane %d bytes, byte 3 = %#x, byte 4 = %#x, want %d, 0, 0xFF", len(got), got[3], got[4], RowBytes*Height)
	}
	if got := w.data[idx(0x13)]; len(got) != RowBytes*Height || got[100*RowBytes+4] != 0 || got[99*RowBytes+4] != 0xFF {
		t.Fatalf("new plane: byte (100,4) = %#x, (99,4) = %#x, want 0 and 0xFF", got[100*RowBytes+4], got[99*RowBytes+4])
	}
	if got, want := w.data[idx(0x90)], []byte{0x00, 0x00, 0x01, 0x8F, 0x00, 0x00, 0x01, 0x2B, 0x01}; !bytes.Equal(got, want) {
		t.Fatalf("partial window % X, want % X (the whole glass)", got, want)
	}
	// The five tables of `git show e99beb3e:drivers/panel/window.go`, written
	// out so that a change to pathDUTables cannot move this test with it: VCOM
	// and WW GND for 3 frames, BW (the clearing drive) VDL for 12 (0x8C), WB (the
	// black drive) VDH for 3 (0x43), BB GND for 3; 42 bytes each, the rest zero.
	for i, phase := range []byte{0x03, 0x03, 0x8C, 0x43, 0x03} {
		want := make([]byte, 42)
		copy(want, []byte{0x01, phase, 0x00, 0x00, 0x00, 0x01})
		if got := w.data[idx(0x20+byte(i))]; !bytes.Equal(got, want) {
			t.Fatalf("table %#x = % X, want the e99beb3e step table % X", 0x20+i, got, want)
		}
	}
	if w.data[idx(0x22)][1] != 0x8C || w.data[idx(0x23)][1] != 0x43 {
		t.Fatalf("clearing %#x, black %#x, want 0x8C (12 frames) and 0x43 (3 frames)", w.data[idx(0x22)][1], w.data[idx(0x23)][1])
	}

	w.cmds, w.data = nil, nil
	if _, err := u.Update(boot, d, planeRow(4, 100, 110), planeRow(5, 100, 110)); err != nil || powerUps != 1 {
		t.Fatalf("second Update: %v after %d power-ups, want nil and still 1", err, powerUps)
	}
	if !bytes.Equal(w.cmds, stepStream) {
		t.Fatalf("second Update commands % X, want the step alone % X", w.cmds, stepStream)
	}

	u.Reset() // a full refresh cut the power
	w.cmds, w.data = nil, nil
	if _, err := u.Update(boot, d, planeRow(5, 100, 110), planeRow(6, 100, 110)); err != nil || powerUps != 2 {
		t.Fatalf("Update after Reset: %v after %d power-ups, want nil and 2", err, powerUps)
	}
	if !bytes.Equal(w.cmds, first) {
		t.Fatalf("Update after Reset commands % X, want the full power-up % X", w.cmds, first)
	}
}

func TestFastUpdaterStopsWhenPowerOnNeverCompletes(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x04: 1 << 30}
	var u FastUpdater
	if _, err := u.Update(boot, d, planeRow(0, 0, 1), planeRow(1, 0, 1)); err == nil {
		t.Fatalf("Update succeeded although BUSY never rose after power on")
	}
	for _, c := range w.cmds {
		if c == 0x12 {
			t.Fatalf("refresh sent after a failed power on")
		}
	}
	if u.powered {
		t.Fatalf("a failed power-up left the updater marked powered")
	}
}

// UpdateUI is the update of the menu's row moves and the pause mark: the same
// step with a longer black drive (the W2K table 0x23, white to black) so that
// a pixel going white to black lands black, not grey (esp32cam,
// PANEL-DEMO-S2d-CAM failure 2): VDH for 6 frames (0x46) against Update's 3
// (0x43). The 12-frame clearing drive (0x22 = 0x8C) is kept. Update, which Life
// and Boids use, is unchanged.
func TestFastUpdaterUIHasALongerBlackDriveAndUpdateKeepsTheOld(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x04: 300, 0x12: 297}
	var u FastUpdater
	tables := func() (got [5]byte) {
		for i, c := range w.cmds {
			if c >= 0x20 && c <= 0x24 {
				if p := w.data[i]; len(p) != 42 || p[0] != 0x01 || !bytes.Equal(p[2:6], []byte{0, 0, 0, 1}) || !bytes.Equal(p[6:], make([]byte, 36)) {
					t.Fatalf("table %#x = % X, want the step table form 01 <phase> 00 00 00 01 and zeros", c, p)
				}
				got[c-0x20] = w.data[i][1]
			}
		}
		return
	}
	w.cmds, w.data = nil, nil
	if _, err := u.UpdateUI(boot, d, planeRow(3, 0, 300), planeRow(4, 100, 110)); err != nil {
		t.Fatalf("UpdateUI: %v", err)
	}
	if got, want := tables(), [5]byte{0x03, 0x03, 0x8C, 0x46, 0x03}; got != want {
		t.Fatalf("UpdateUI tables' phase bytes % X, want % X (BW 12 frames, WB 6 frames)", got, want)
	}
	w.cmds, w.data = nil, nil
	if _, err := u.Update(boot, d, planeRow(4, 100, 110), planeRow(5, 100, 110)); err != nil {
		t.Fatalf("Update: %v", err)
	}
	if got, want := tables(), [5]byte{0x03, 0x03, 0x8C, 0x43, 0x03}; got != want {
		t.Fatalf("Update tables' phase bytes % X, want % X (Life and Boids keep today's 3-frame black drive)", got, want)
	}
	w.cmds, w.data = nil, nil
	if _, err := u.UpdateUI(boot, d, planeRow(5, 100, 110), planeRow(6, 100, 110)); err != nil || !bytes.Equal(w.cmds, stepStream) {
		t.Fatalf("a second UpdateUI: %v, commands % X, want the step alone % X", err, w.cmds, stepStream)
	}
}

// FastUpdater.GreyRefresh is Show.Grey's function for the demo: a four-grey
// refresh is a full refresh, which powers the panel off, so the updater is reset
// first and the next fast update powers up again. Our grey tables only drive
// toward black, from white, so the refresh starts with a GC full refresh to
// white (the vendor's full update) and only then drives the greys: the entry no
// longer ghosts the scene before it, and the second refresh no longer doses the
// picture twice. (The firmware sets show.Grey = fast.GreyRefresh(boot, &display).)
func TestFastUpdaterGreyRefreshClearsToWhiteFirst(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x04: 300, 0x12: 297, 0x17: 637}
	powerUps := 0
	lines := boot.Lines
	boot.Lines = func() { powerUps++; lines() }
	var u FastUpdater
	if _, err := u.Update(boot, d, planeRow(3, 0, 300), planeRow(4, 100, 110)); err != nil || powerUps != 1 {
		t.Fatalf("Update: %v after %d power-ups", err, powerUps)
	}
	var grey func(tables *[5][42]byte, a, b func(y int, dst []byte)) error = u.GreyRefresh(boot, d)
	tb, _ := uc8179.GreyTables(uc8179.GreyDrive{N: 24, D1: 1, D2: 3, D3: 24})
	old, nw := planeRows()
	for round := 1; round <= 2; round++ { // the entry refresh, then the ramp's
		w.cmds, w.data = nil, nil
		before := powerUps
		if err := grey(&tb, old, nw); err != nil {
			t.Fatalf("round %d: Grey: %v", round, err)
		}
		full := []byte{0x00, 0x01, 0x06, 0x30, 0x61, 0x82, 0x50, 0x60, 0xE3, 0x10, 0x13, 0x20, 0x21, 0x22, 0x23, 0x24, 0x17, 0x07}
		if want := append(append([]byte{}, full...), full...); !bytes.Equal(w.cmds, want) || powerUps != before+2 {
			t.Fatalf("round %d: %d power-ups, commands % X, want two full updates (the white clear, then the greys) % X", round, powerUps-before, w.cmds, want)
		}
		at := func(n int, c byte) []byte { // the data of the n-th occurrence of c
			for i, x := range w.cmds {
				if x == c {
					if n == 0 {
						return w.data[i]
					}
					n--
				}
			}
			t.Fatalf("no command %#x", c)
			return nil
		}
		for n, plane := range []byte{0x10, 0x13} {
			if p := at(0, plane); len(p) != RowBytes*Height || bytes.Count(p, []byte{0xFF}) != len(p) {
				t.Fatalf("round %d: the clear's plane %#x is not all white", round, plane)
			}
			if p := at(1, plane); bytes.Count(p, []byte{0xFF}) == len(p) {
				t.Fatalf("round %d: the grey refresh's plane %#x (%d) is all white", round, plane, n)
			}
		}
		if got := at(0, 0x22); !bytes.Equal(got, gcTables[2][:]) {
			t.Fatalf("round %d: the clear's BW table % X, want the GC table % X", round, got[:6], gcTables[2][:6])
		}
		if got := at(1, 0x22); !bytes.Equal(got, tb[2][:]) {
			t.Fatalf("round %d: the grey refresh's BW table % X, want the caller's % X", round, got[:6], tb[2][:6])
		}
		if got := u.Grey; got != (GreyTimes{ClearMs: 637, GreyMs: 637}) {
			t.Fatalf("round %d: times %+v, want both refreshes' BUSY low time (637)", round, got)
		}
	}
	w.cmds, w.data = nil, nil
	before := powerUps
	if _, err := u.Update(boot, d, planeRow(4, 100, 110), planeRow(5, 100, 110)); err != nil || powerUps != before+1 {
		t.Fatalf("Update after the grey refresh: %v after %d more power-ups, want 1 (the updater was reset)", err, powerUps-before)
	}
}

// A white clear that fails stops the refresh: the greys are not driven onto a
// glass of unknown state.
func TestFastUpdaterGreyRefreshStopsWhenTheClearFails(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x17: 15000}
	var u FastUpdater
	tb, _ := uc8179.GreyTables(uc8179.GreyDrive{N: 24, D1: 1, D2: 3, D3: 24})
	old, nw := planeRows()
	w.cmds, w.data = nil, nil
	if err := u.GreyRefresh(boot, d)(&tb, old, nw); err == nil {
		t.Fatal("a failed clear gave no error")
	}
	if n := bytes.Count(w.cmds, []byte{0x17}); n != 1 {
		t.Fatalf("%d auto sequences after a failed clear, want only the clear's", n)
	}
}
