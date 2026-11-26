package panel

import (
	"bytes"
	"testing"
)

// planeRow fills row y of a plane that is all white but for one black column
// byte at x byte col in the rows from..to.
func planeRow(col, from, to int) func(y int, dst []byte) {
	return func(y int, dst []byte) {
		whiteRow(y, dst)
		if y >= from && y < to {
			dst[col] = 0
		}
	}
}

// TestPartialFrameSequence: the stream of one whole-window partial update on a
// freshly reset controller: setup, the old plane on 0x10, the new plane on
// 0x13, partial mode on over the whole glass, the five vendor DU tables, power
// on, refresh, partial mode off and power off; the planes are 300 rows each.
func TestPartialFrameSequence(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x04: 300, 0x12: 297, 0x02: 50}
	w.cmds, w.data = nil, nil
	low, err := boot.PartialFrame(d, planeRow(3, 0, 300), planeRow(4, 100, 110))
	if err != nil || low != 297 {
		t.Fatalf("PartialFrame = %d, %v, want 297, nil", low, err)
	}
	want := []byte{0x00, 0x01, 0x06, 0x30, 0x61, 0x82, 0x50, 0x60, 0xE3, 0x10, 0x13, 0x91, 0x90,
		0x20, 0x21, 0x22, 0x23, 0x24, 0x04, 0x12, 0x92, 0x02}
	if !bytes.Equal(w.cmds, want) {
		t.Fatalf("commands % X, want % X", w.cmds, want)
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
	if got, wantWin := w.data[idx(0x90)], []byte{0x00, 0x00, 0x01, 0x8F, 0x00, 0x00, 0x01, 0x2B, 0x01}; !bytes.Equal(got, wantWin) {
		t.Fatalf("partial window % X, want % X (the whole glass)", got, wantWin)
	}
	for i, tbl := range duTables {
		if got := w.data[idx(0x20+byte(i))]; !bytes.Equal(got, tbl[:]) {
			t.Fatalf("table %#x = % X, want the vendor DU table % X", 0x20+i, got[:6], tbl[:6])
		}
	}
}

func TestPartialFrameStopsWhenPowerOnNeverCompletes(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x04: 1 << 30}
	if _, err := boot.PartialFrame(d, planeRow(0, 0, 1), planeRow(1, 0, 1)); err == nil {
		t.Fatalf("PartialFrame succeeded although BUSY never rose after power on")
	}
	for _, c := range w.cmds {
		if c == 0x12 {
			t.Fatalf("refresh sent after a failed power on")
		}
	}
}
