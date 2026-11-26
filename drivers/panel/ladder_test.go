package panel

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
)

// planes are the two planes of the four-grey tests, the same row for every row
// of the page: old (0x10) and new (0x13) bits of four bands in the pair
// convention (columns 15-24 light grey, 25-34 dark grey, 35-44 black, the rest
// white).
func planes() (o, n [RowBytes]byte) {
	for col := range RowBytes {
		bandB, bandC, bandD := col >= 15 && col < 25, col >= 25 && col < 35, col >= 35 && col < 45
		if !bandC && !bandD {
			o[col] = 0xFF
		}
		if !bandB && !bandD {
			n[col] = 0xFF
		}
	}
	return
}

// planeRows are the rows of planes, as the callbacks of FourGrey.
func planeRows() (old, new func(y int, dst []byte)) {
	o, n := planes()
	return func(_ int, dst []byte) { copy(dst, o[:]) }, func(_ int, dst []byte) { copy(dst, n[:]) }
}

// The four-grey full refresh: the full update's stream with the caller's five
// tables and two caller planes, bytes 0x10 and 0x13, and no tables of ours in
// the setup. The default setup is the one the other updates send.
func TestFourGreyStream(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x17: 637}
	tb, _ := uc8179.GreyTables(uc8179.GreyDrive{N: 30, D1: 10, D2: 20, D3: 30})
	old, nw := planes()
	row := func(p [RowBytes]byte) func(y int, dst []byte) {
		return func(_ int, dst []byte) { copy(dst, p[:]) }
	}
	w.cmds, w.data = nil, nil
	low, err := boot.FourGrey(d, &tb, row(old), row(nw))
	if err != nil || low != 637 {
		t.Fatalf("FourGrey = %d, %v, want 637, nil", low, err)
	}
	want := []byte{0x00, 0x01, 0x06, 0x30, 0x61, 0x82, 0x50, 0x60, 0xE3, 0x10, 0x13, 0x20, 0x21, 0x22, 0x23, 0x24, 0x17, 0x07}
	if !bytes.Equal(w.cmds, want) {
		t.Fatalf("commands % X, want % X", w.cmds, want)
	}
	at := func(c byte) int {
		for i, x := range w.cmds {
			if x == c {
				return i
			}
		}
		t.Fatalf("no command %#x", c)
		return -1
	}
	if got := w.data[at(0x00)]; !bytes.Equal(got, []byte{0x3F, 0x4D}) {
		t.Fatalf("panel setting % X, want 3F 4D", got)
	}
	if got := w.data[at(0x30)]; !bytes.Equal(got, []byte{0x09}) {
		t.Fatalf("PLL byte % X, want 09", got)
	}
	if p := w.data[at(0x10)]; len(p) != RowBytes*Height || p[15] != 0xFF || p[25] != 0x00 || p[RowBytes+15] != 0xFF {
		t.Fatalf("old plane: %d bytes, byte 15 = %#x, byte 25 = %#x, want %d, 0xFF, 0", len(p), p[15], p[25], RowBytes*Height)
	}
	if p := w.data[at(0x13)]; len(p) != RowBytes*Height || p[15] != 0x00 || p[25] != 0xFF || p[35] != 0x00 {
		t.Fatalf("new plane: byte 15 = %#x, byte 25 = %#x, byte 35 = %#x, want 0, 0xFF, 0", p[15], p[25], p[35])
	}
	for i := range tb {
		if got := w.data[at(0x20+byte(i))]; !bytes.Equal(got, tb[i][:]) {
			t.Fatalf("table %#x on the wire % X, want % X", 0x20+i, got[:4], tb[i][:4])
		}
	}
	if got := w.data[at(0x17)]; !bytes.Equal(got, []byte{0xA5}) {
		t.Fatalf("auto sequence parameter % X, want A5", got)
	}
}

// Show.Grey takes five tables, two planes and returns an error; GreyRefresh is
// that function over FourGrey, so merging the Picture in four greys is one line.
func TestGreyRefreshIsShowGreysFunction(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x17: 637}
	var grey func(tables *[5][42]byte, a, b func(y int, dst []byte)) error = boot.GreyRefresh(d)
	tb, _ := uc8179.GreyTables(uc8179.GreyDrive{N: 30, D1: 10, D2: 20, D3: 30})
	old, nw := planeRows()
	w.cmds, w.data = nil, nil
	if err := grey(&tb, old, nw); err != nil {
		t.Fatalf("Grey: %v", err)
	}
	want := []byte{0x00, 0x01, 0x06, 0x30, 0x61, 0x82, 0x50, 0x60, 0xE3, 0x10, 0x13, 0x20, 0x21, 0x22, 0x23, 0x24, 0x17, 0x07}
	if !bytes.Equal(w.cmds, want) {
		t.Fatalf("commands % X, want % X", w.cmds, want)
	}
}
