package uc8179

import (
	"bytes"
	"errors"
	"testing"
)

// The tables are ours, built from the ladder's parameters in the shipped form
// (PANEL-GRAY-6 note, sections 2-3): one 6-byte group each, byte 0 = 0x01, which
// makes the chip read the phase bytes at one frame each; then the phase bytes
// (level in bits 7-6, frames in bits 5-0), and a repeat of 1 (a repeat of 0 ends
// the refresh). VCOM and WW are `01 N 00 00 00 01`, no drive; each grey pair is
// `01 (0x40|D) (N-D) 00 00 01`: D frames of VDH toward black, then GND to N.
// Tables 0x20 to 0x24 are VCOM, WW, BW, WB, BB, all N frames (the lockstep
// rule), the rest of each 42 bytes zero.
func TestGreyTablesAreTheShippedGroupsFromTheLadderParameters(t *testing.T) {
	tab, err := GreyTables(GreyDrive{N: 30, D1: 10, D2: 20, D3: 30})
	if err != nil {
		t.Fatal(err)
	}
	want := [5][]byte{
		{0x01, 0x1E, 0x00, 0x00, 0x00, 0x01}, // 20 VCOM
		{0x01, 0x1E, 0x00, 0x00, 0x00, 0x01}, // 21 WW: band A, no drive
		{0x01, 0x54, 0x0A, 0x00, 0x00, 0x01}, // 22 BW: band C, D2 = 20
		{0x01, 0x4A, 0x14, 0x00, 0x00, 0x01}, // 23 WB: band B, D1 = 10
		{0x01, 0x5E, 0x00, 0x00, 0x00, 0x01}, // 24 BB: band D, D3 = 30
	}
	for i := range tab {
		if !bytes.Equal(tab[i][:6], want[i]) {
			t.Fatalf("table %#x starts % X, want % X", 0x20+i, tab[i][:6], want[i])
		}
		for j, b := range tab[i][6:] {
			if b != 0 {
				t.Fatalf("table %#x has byte %#x at %d, want zero after the group", 0x20+i, b, 6+j)
			}
		}
	}
}

// A drive of zero frames is the same group as no drive, byte 0 is always 1 and
// the repeat byte is always 1: a zero repeat would end the refresh at once, and
// a zero byte 0 would make the chip read the counts in its long unit.
func TestGreyTablesNeverEndTheRefreshAtOnce(t *testing.T) {
	tab, err := GreyTables(GreyDrive{N: 7, D1: 0, D2: 3, D3: 7})
	if err != nil {
		t.Fatal(err)
	}
	if got := tab[3][:6]; !bytes.Equal(got, []byte{0x01, 0x07, 0x00, 0x00, 0x00, 0x01}) { // WB, D = 0
		t.Fatalf("a drive of 0 gives % X, want 01 07 00 00 00 01", got)
	}
	for i := range tab {
		if tab[i][0] != 0x01 || tab[i][5] != 0x01 {
			t.Fatalf("table %#x byte 0 %#x and repeat %#x, want 1 and 1", 0x20+i, tab[i][0], tab[i][5])
		}
		if f := int(tab[i][1]&0x3F) + int(tab[i][2]&0x3F); f != 7 {
			t.Fatalf("table %#x plays %d frames, want 7 (lockstep)", 0x20+i, f)
		}
	}
}

// N runs 1 to 63 (the 6-bit frame field), D from 0 to N. Anything else is
// refused with ErrGreyDrive; nothing may leak into the level bits of a phase byte.
func TestGreyTablesBounds(t *testing.T) {
	for _, d := range []GreyDrive{{N: 64}, {N: 0}, {N: 30, D1: 31}, {N: 30, D3: -1}, {N: 255, D2: 255}, {N: -5}, {N: 63, D2: 64}} {
		if _, err := GreyTables(d); !errors.Is(err, ErrGreyDrive) {
			t.Fatalf("GreyTables(%+v) error %v, want ErrGreyDrive", d, err)
		}
	}
	for _, d := range []GreyDrive{{N: 63, D1: 21, D2: 42, D3: 63}, {N: 1, D1: 0, D2: 0, D3: 1}, {N: 40, D1: 13, D2: 26, D3: 40}} {
		tab, err := GreyTables(d)
		if err != nil {
			t.Fatalf("GreyTables(%+v): %v", d, err)
		}
		for i := range tab {
			if f := int(tab[i][1]&0x3F) + int(tab[i][2]&0x3F); f != d.N || tab[i][5] != 1 || tab[i][1]&0xC0 > 0x40 || tab[i][2]&0xC0 != 0 {
				t.Fatalf("%+v: table %#x % X plays %d frames, want %d with level bits only 00 or 01", d, 0x20+i, tab[i][:6], f, d.N)
			}
		}
	}
}

// The default drive is the ladder's (measured on the glass): N = 24 frames
// (163 + 19.8 N = 638 ms), the light grey after 1 frame of drive (0.79 of
// white), the dark after 3 (about 0.42, interpolated between 2 and 4), black
// after all 24 (0.03). Its five tables are pinned.
func TestDefaultGreyDriveIsTheMeasuredOne(t *testing.T) {
	if DefaultGreyDrive != (GreyDrive{N: 24, D1: 1, D2: 3, D3: 24}) {
		t.Fatalf("default drive %+v, want N 24, D1 1, D2 3, D3 24", DefaultGreyDrive)
	}
	tab, err := GreyTables(DefaultGreyDrive)
	if err != nil {
		t.Fatal(err)
	}
	want := [5][]byte{
		{0x01, 0x18, 0x00, 0x00, 0x00, 0x01}, // 20 VCOM: 24 frames
		{0x01, 0x18, 0x00, 0x00, 0x00, 0x01}, // 21 WW
		{0x01, 0x43, 0x15, 0x00, 0x00, 0x01}, // 22 BW (dark): VDH 3, GND 21
		{0x01, 0x41, 0x17, 0x00, 0x00, 0x01}, // 23 WB (light): VDH 1, GND 23
		{0x01, 0x58, 0x00, 0x00, 0x00, 0x01}, // 24 BB (black): VDH 24
	}
	for i := range want {
		if !bytes.Equal(tab[i][:6], want[i]) {
			t.Fatalf("table %#x starts % X, want % X", 0x20+i, tab[i][:6], want[i])
		}
	}
}

// The level-to-pair map is one table of four distinct pair states, in the
// order the controller's tables give the greys: white (1,1) WW, light (1,0) WB,
// dark (0,1) BW, black (0,0) BB (1 = white in a plane, plane order old, new).
func TestGreyPairIsOneTableOfFourDistinctStates(t *testing.T) {
	want := [4][2]byte{{1, 1}, {1, 0}, {0, 1}, {0, 0}}
	if GreyPair != want {
		t.Fatalf("GreyPair = %v, want %v", GreyPair, want)
	}
	seen := map[[2]byte]bool{}
	for lvl, p := range GreyPair {
		if p[0] > 1 || p[1] > 1 || seen[p] {
			t.Fatalf("level %d: pair %v repeats or is not two bits", lvl, p)
		}
		seen[p] = true
	}
	if len(seen) != 4 {
		t.Fatalf("%d pair states, want 4", len(seen))
	}
}
