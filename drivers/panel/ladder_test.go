package panel

import (
	"bytes"
	"errors"
	"strings"
	"testing"
)

// The tables of one ladder run in the shipped form (PANEL-GRAY-6, section 3): a
// byte 0 of 0x01 makes the chip read the rest as packed phases, level in bits
// 7–6 (00 GND, 01 VDH, 10 VDL), frames in bits 5–0, one frame each, with the
// repeat in byte 5. Any other byte 0 makes it read 6-byte groups whose counts
// are about 100 frames each (PANEL-LADDER-2 measured 1263 ms a count).

// packedFrames is the number of frames the chip plays from a table in the
// shipped form: the frames of its four phases, times the repeat.
func packedFrames(table [42]byte) int {
	if table[0] != 0x01 {
		return -1 // not the shipped form
	}
	n := 0
	for _, b := range table[1:5] {
		n += int(b & 0x3F)
	}
	return n * int(table[5])
}

// groupFrames is the number of counts the chip plays from one table in the group
// form: the sum of the four counts times the repeat of each group, up to the
// first group that ends the refresh (repeat 0, or all four counts 0). For P3.
func groupFrames(table [42]byte) int {
	n := 0
	for g := 0; g+6 <= len(table); g += 6 {
		grp := table[g : g+6]
		counts := int(grp[1]) + int(grp[2]) + int(grp[3]) + int(grp[4])
		if grp[5] == 0 || counts == 0 {
			break
		}
		n += counts * int(grp[5])
	}
	return n
}

// The golden: n=30 with d = 10, 20, 30, the five tables of PANEL-LADDER-3.
func TestLadderTablesForOneRun(t *testing.T) {
	tb, err := LadderTables(30, 10, 20, 30)
	if err != nil {
		t.Fatal(err)
	}
	want := [5][]byte{
		{0x01, 0x1E, 0x00, 0x00, 0x00, 0x01}, // 0x20 VCOM: GND for 30 frames
		{0x01, 0x1E, 0x00, 0x00, 0x00, 0x01}, // 0x21 WW: band A, no drive
		{0x01, 0x54, 0x0A, 0x00, 0x00, 0x01}, // 0x22 BW: band C, VDH 20 then GND 10
		{0x01, 0x4A, 0x14, 0x00, 0x00, 0x01}, // 0x23 WB: band B, VDH 10 then GND 20
		{0x01, 0x5E, 0x00, 0x00, 0x00, 0x01}, // 0x24 BB: band D, VDH 30 then GND 0
	}
	for i := range want {
		w := append(append([]byte{}, want[i]...), make([]byte, 42-len(want[i]))...)
		if !bytes.Equal(tb[i][:], w) {
			t.Fatalf("table %#x = % X, want % X", 0x20+i, tb[i][:], w)
		}
	}
}

// d = 0 is no drive: the table is the VCOM/WW form `01 n 00 00 00 01`, not a
// VDH phase of 0 frames.
func TestLadderTableWithNoDriveStillPlaysItsFrames(t *testing.T) {
	tb, err := LadderTables(30, 0, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	for i := range tb {
		if want := []byte{0x01, 0x1E, 0x00, 0x00, 0x00, 0x01}; !bytes.Equal(tb[i][:6], want) {
			t.Fatalf("d=0,0,0: table %#x starts % X, want % X", 0x20+i, tb[i][:6], want)
		}
	}
}

// Every table of every run plays n frames, as the chip counts them in the
// shipped form, whatever the drive: the predicted and the encoded frame counts
// agree, up to the 63 of the 6-bit field.
func TestLadderEncodedFramesAreThePredictedOnes(t *testing.T) {
	check := func(n, d1, d2, d3 int) {
		tb, err := LadderTables(n, d1, d2, d3)
		if err != nil {
			t.Fatalf("n=%d d=%d,%d,%d: %v", n, d1, d2, d3, err)
		}
		for i := range tb {
			if f := packedFrames(tb[i]); f != n {
				t.Fatalf("n=%d d=%d,%d,%d: table %#x plays %d frames, want %d", n, d1, d2, d3, 0x20+i, f, n)
			}
			if tb[i][0] != 0x01 {
				t.Fatalf("table %#x byte 0 = %#x, want 0x01 (any other makes the chip read groups of ~100 frames)", 0x20+i, tb[i][0])
			}
		}
	}
	for _, r := range LadderRuns {
		check(r.N, r.D[0], r.D[1], r.D[2])
	}
	check(63, 21, 42, 63)
	check(1, 0, 0, 1)
}

// d must fit the 6-bit frame field together with the VDH level: 0x40|d is only
// a VDH phase of d frames for d up to 63.
func TestLadderTablesRefuseWhatThePackedFieldCannotHold(t *testing.T) {
	for _, c := range [][4]int{{64, 10, 20, 30}, {30, 31, 0, 0}, {30, -1, 0, 0}, {0, 0, 0, 0}, {255, 0, 0, 64}} {
		if _, err := LadderTables(c[0], c[1], c[2], c[3]); err == nil {
			t.Fatalf("LadderTables%v: no error, want one (n and d are 0–63 in a 6-bit field, d at most n)", c)
		}
	}
	for _, c := range [][4]int{{63, 0, 0, 63}, {1, 0, 0, 1}, {63, 21, 42, 63}} {
		if _, err := LadderTables(c[0], c[1], c[2], c[3]); err != nil {
			t.Fatalf("LadderTables%v: %v, want none", c, err)
		}
	}
	// A d that is out of the field must not turn into another level: 0x40|64
	// would be VDL 0 frames.
	if tb, err := LadderTables(63, 63, 63, 63); err != nil || tb[4][1] != 0x7F {
		t.Fatalf("d=63 gave %v, %#x, want 0x7F (VDH 63)", err, tb[4][1])
	}
}

// The P3 tables: the group form with a byte 0 of 0x41 (PANEL-GRAY-6, section 3),
// the same five at n = 6: `41 d (n-d) 00 00 01`, and `41 n 00 00 00 01` for no
// drive. If the chip reads the whole byte 0 (not its low two bits) as 0x01 it
// reads groups: the counts are the counts, n of them.
func TestLadderGroupTablesForP3(t *testing.T) {
	tb, err := LadderGroupTables(0x41, 6, 2, 4, 6)
	if err != nil {
		t.Fatal(err)
	}
	want := [5][]byte{
		{0x41, 0x06, 0x00, 0x00, 0x00, 0x01}, // VCOM
		{0x41, 0x06, 0x00, 0x00, 0x00, 0x01}, // WW
		{0x41, 0x04, 0x02, 0x00, 0x00, 0x01}, // BW d2 = 4
		{0x41, 0x02, 0x04, 0x00, 0x00, 0x01}, // WB d1 = 2
		{0x41, 0x06, 0x00, 0x00, 0x00, 0x01}, // BB d3 = 6 = n
	}
	for i := range want {
		w := append(append([]byte{}, want[i]...), make([]byte, 42-len(want[i]))...)
		if !bytes.Equal(tb[i][:], w) {
			t.Fatalf("P3 table %#x = % X, want % X", 0x20+i, tb[i][:6], want[i])
		}
		if groupFrames(tb[i]) != 6 {
			t.Fatalf("P3 table %#x plays %d counts, want 6", 0x20+i, groupFrames(tb[i]))
		}
	}
	for _, bad := range [][4]int{{0, 0, 0, 0}, {256, 0, 0, 0}, {6, 7, 0, 0}, {6, 0, -1, 0}} {
		if _, err := LadderGroupTables(0x41, bad[0], bad[1], bad[2], bad[3]); err == nil {
			t.Fatalf("LadderGroupTables(0x41, %v): no error", bad)
		}
	}
}

// The run list: PANEL-GRAY-6's short sweep, n = 1, 3, 6, 12, 18, 24, 30 with
// d = n/3, 2n/3, n (rounded down), then the two other discriminating runs at
// n = 30 (the third, 10/20/30, is the sweep's own). Every run is under a second.
func TestLadderRunsAreTheSpecs(t *testing.T) {
	want := []LadderRun{
		{1, [3]int{0, 0, 1}}, {3, [3]int{1, 2, 3}}, {6, [3]int{2, 4, 6}}, {12, [3]int{4, 8, 12}},
		{18, [3]int{6, 12, 18}}, {24, [3]int{8, 16, 24}}, {30, [3]int{10, 20, 30}},
		{30, [3]int{0, 0, 0}}, {30, [3]int{30, 30, 30}},
	}
	if len(LadderRuns) != len(want) {
		t.Fatalf("%d runs, want %d", len(LadderRuns), len(want))
	}
	for i := range want {
		if LadderRuns[i] != want[i] {
			t.Fatalf("run %d = %+v, want %+v", i, LadderRuns[i], want[i])
		}
	}
}

// The prediction, corrected by verify: the leading 01 and the repeat byte are one
// frame each, so a table plays n + 2 frames and low_ms ≈ 189 + 12.6 n at FRS
// 0x09, to the nearest ms: 202, 227, 265, 340, 416, 491 and 567 for n = 1, 3, 6,
// 12, 18, 24 and 30 (the brief's list says 568 for n = 30; its own formula gives
// 567). The tolerance is ±15 ms either way.
func TestLadderPredictedLowMs(t *testing.T) {
	for n, want := range map[int]int{1: 202, 3: 227, 6: 265, 12: 340, 18: 416, 24: 491, 30: 567, 63: 983} {
		if got := PredictedLowMs(n); got != want {
			t.Fatalf("PredictedLowMs(%d) = %d, want %d", n, got, want)
		}
	}
}

// The two planes: byte columns of 8 px, in the four-grey Picture's convention
// (bit 1 white; a pixel's pair is (old, new)): the reference strips x 0–39 and
// 360–399 and band A x 40–119 are white (1,1); band B x 120–199 light (1,0);
// band C x 200–279 dark (0,1); band D x 280–359 black (0,0).
func TestLadderPlanes(t *testing.T) {
	old, nw := LadderPlanes()
	pair := func(col int) [2]byte { return [2]byte{old[col], nw[col]} }
	for _, c := range []struct {
		cols     [2]int
		old, new byte
		name     string
	}{
		{[2]int{0, 4}, 0xFF, 0xFF, "white reference strip"},
		{[2]int{5, 14}, 0xFF, 0xFF, "band A, white"},
		{[2]int{15, 24}, 0xFF, 0x00, "band B, light grey"},
		{[2]int{25, 34}, 0x00, 0xFF, "band C, dark grey"},
		{[2]int{35, 44}, 0x00, 0x00, "band D, black"},
		{[2]int{45, 49}, 0xFF, 0xFF, "black reference strip (in band A's pair, driven by nothing)"},
	} {
		for col := c.cols[0]; col <= c.cols[1]; col++ {
			if p := pair(col); p != [2]byte{c.old, c.new} {
				t.Fatalf("%s, byte column %d: (old %#x, new %#x), want (%#x, %#x)", c.name, col, p[0], p[1], c.old, c.new)
			}
		}
	}
}

// The bands' pairs pick the tables that carry their drive: band A (1,1) the WW
// table, which drives nothing; light (1,0) WB with d1; dark (0,1) BW with d2;
// black (0,0) BB with d3. This is the table roles of the Picture's own tables.
func TestLadderPairsPickTheTablesThatDriveThem(t *testing.T) {
	tb, _ := LadderTables(30, 10, 20, 30)
	table := map[[2]int]int{{1, 1}: 1, {1, 0}: 3, {0, 1}: 2, {0, 0}: 4} // (old, new) -> 0x20 + index
	drive := func(pair [2]int) int {                                    // frames of the VDH phase (level 01 in bits 7–6 of byte 1)
		g := tb[table[pair]]
		return int(g[1]&0x3F) * boolInt(g[1]>>6 == 1)
	}
	if drive([2]int{1, 1}) != 0 || drive([2]int{1, 0}) != 10 || drive([2]int{0, 1}) != 20 || drive([2]int{0, 0}) != 30 {
		t.Fatalf("drive of white, light, dark, black = %d, %d, %d, %d, want 0, 10, 20, 30",
			drive([2]int{1, 1}), drive([2]int{1, 0}), drive([2]int{0, 1}), drive([2]int{0, 0}))
	}
}

func boolInt(b bool) int {
	if b {
		return 1
	}
	return 0
}

// The page before each ladder run: white, with the black reference strip at
// x 360–399 (bit 1 white), so the ladder's (0,0) strips keep what it drew.
func TestLadderBasePage(t *testing.T) {
	var row [RowBytes]byte
	LadderBaseRow(7, row[:])
	for col, b := range row {
		want := byte(0xFF)
		if col >= 45 {
			want = 0x00
		}
		if b != want {
			t.Fatalf("base page byte %d = %#x, want %#x", col, b, want)
		}
	}
}

func TestLadderLines(t *testing.T) {
	for _, c := range []struct{ got, want string }{
		{string(AppendLadderStart(nil, LadderRun{30, [3]int{10, 20, 30}}, 123456)), "ladder n=30 d=10,20,30 start t=123456\n"},
		{string(AppendLadderOK(nil, LadderRun{6, [3]int{2, 4, 6}}, 165, nil)), "ok ladder low_ms=165 frames=6 d=2,4,6\n"},
		{string(AppendLadderOK(nil, LadderRun{6, [3]int{2, 4, 6}}, 3, ErrBusy)), "err busy low_ms=3\n"},
		{string(AppendRateOK(nil, 283, 0x06, 2, nil)), "ok rate low_ms=283 frs=0x06 psr=2\n"},
		{string(AppendRateOK(nil, 103, 0x0F, 1, nil)), "ok rate low_ms=103 frs=0x0F psr=1\n"},
		{string(AppendRateOK(nil, 0, 0x09, 2, ErrBusy)), "err busy low_ms=0\n"},
		{string(AppendRetention(nil, "white", 4242)), "ladder retention white t=4242\n"},
		{string(AppendRetention(nil, "black", 99)), "ladder retention black t=99\n"},
		{string(AppendP3Start(nil, 0x41, LadderRun{6, [3]int{2, 4, 6}}, 777)), "ladder p3 byte0=0x41 n=6 d=2,4,6 start t=777\n"},
		{string(AppendP3OK(nil, 7741, 0x41, 6, nil)), "ok p3 low_ms=7741 byte0=0x41 n=6\n"},
		{string(AppendP3OK(nil, 15000, 0x41, 6, ErrBusy)), "err busy low_ms=15000\n"},
	} {
		if c.got != c.want {
			t.Fatalf("got %q, want %q", c.got, c.want)
		}
	}
}

// The frame-rate probe's tables are the shipped form: one VDH phase of 12
// frames (01 4C 00 00 00 01), the same five in every run. Each run is followed
// by a white clear (the plan test below), because the drive is one-way.
func TestRateTables(t *testing.T) {
	for i, tbl := range RateTables {
		if want := []byte{0x01, 0x4C, 0x00, 0x00, 0x00, 0x01}; !bytes.Equal(tbl[:6], want) || !bytes.Equal(tbl[6:], make([]byte, 36)) || packedFrames(tbl) != 12 {
			t.Fatalf("rate table %#x = % X, want % X (12 frames, shipped form)", 0x20+i, tbl[:6], want)
		}
	}
	if want := []byte{0x06, 0x07, 0x09, 0x0B, 0x0F}; !bytes.Equal(RateFRS, want) {
		t.Fatalf("FRS values % X, want % X (50, 60, 80, 100, 200 Hz)", RateFRS, want)
	}
}

// The four-grey full refresh: the full update's stream with the caller's five
// tables and two caller planes, bytes 0x10 and 0x13, and no tables of ours in
// the setup. The default setup is the one the other updates send.
func TestFourGreyStream(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x17: 637}
	tb, _ := LadderTables(30, 10, 20, 30)
	old, nw := LadderPlanes()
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

// The rate probe's setup: arm A sends the two panel-setting bytes as today,
// arm B one; the PLL byte is the one asked for.
func TestRateRunSetup(t *testing.T) {
	for _, c := range []struct {
		psr  int
		frs  byte
		want []byte
	}{{2, 0x0B, []byte{0x3F, 0x4D}}, {1, 0x0F, []byte{0x3F}}} {
		_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
		w.lowAfter = map[byte]int{0x17: 163}
		white := func(y int, dst []byte) { whiteRow(y, dst) }
		w.cmds, w.data = nil, nil
		low, err := boot.RateRun(d, c.psr, c.frs, white, white)
		if err != nil || low != 163 {
			t.Fatalf("RateRun = %d, %v", low, err)
		}
		for i, cmd := range w.cmds {
			switch cmd {
			case 0x00:
				if !bytes.Equal(w.data[i], c.want) {
					t.Fatalf("psr=%d: panel setting % X, want % X", c.psr, w.data[i], c.want)
				}
			case 0x30:
				if !bytes.Equal(w.data[i], []byte{c.frs}) {
					t.Fatalf("PLL byte % X, want %02X", w.data[i], c.frs)
				}
			case 0x20, 0x21, 0x22, 0x23, 0x24:
				if !bytes.Equal(w.data[i][:6], []byte{0x01, 0x4C, 0, 0, 0, 0x01}) {
					t.Fatalf("table %#x starts % X, want the 12-frame VDH phase 01 4C 00 00 00 01", cmd, w.data[i][:6])
				}
			}
		}
	}
}

// Show.Grey takes five tables, two planes and returns an error; GreyRefresh is
// that function over FourGrey, so merging the Picture in four greys is one line.
func TestGreyRefreshIsShowGreysFunction(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
	w.lowAfter = map[byte]int{0x17: 637}
	var grey func(tables *[5][42]byte, a, b func(y int, dst []byte)) error = boot.GreyRefresh(d)
	tb, _ := LadderTables(30, 10, 20, 30)
	old, nw := LadderPlaneRows()
	w.cmds, w.data = nil, nil
	if err := grey(&tb, old, nw); err != nil {
		t.Fatalf("Grey: %v", err)
	}
	want := []byte{0x00, 0x01, 0x06, 0x30, 0x61, 0x82, 0x50, 0x60, 0xE3, 0x10, 0x13, 0x20, 0x21, 0x22, 0x23, 0x24, 0x17, 0x07}
	if !bytes.Equal(w.cmds, want) {
		t.Fatalf("commands % X, want % X", w.cmds, want)
	}
}

// The reference run's command: `pattern tables <h20> <h21> <h22> <h23> <h24>`,
// one line, five hex fields in the order 0x20–0x24, each a table at its own
// length (1 to 42 bytes; the rest of the 42 is zero), as the crowpanel
// firmware's own `pattern <name>` commands are spelt. None of the bytes is
// compiled in.
func TestParseTablesCommand(t *testing.T) {
	src, _ := LadderTables(30, 10, 20, 30)
	// Made up: each table cut to its own length, as the evidence file's tables
	// are at theirs.
	lens := [5]int{12, 6, 42, 18, 1}
	var fields []string
	var want [5][42]byte
	for i, tbl := range src {
		copy(want[i][:lens[i]], tbl[:lens[i]])
		var hex []byte
		for _, x := range tbl[:lens[i]] {
			hex = append(hex, "0123456789ABCDEF"[x>>4], "0123456789ABCDEF"[x&15])
		}
		fields = append(fields, string(hex))
	}
	line := "pattern tables " + strings.Join(fields, " ")
	var got [5][42]byte
	got[1][41] = 0x77 // a stale byte beyond the table's length is zeroed
	if err := ParseTablesCommand(&got, []byte(line)); err != nil || got != want {
		t.Fatalf("ParseTablesCommand = %v, tables equal %v, want nil and equal", err, got == want)
	}
	var lower [5][42]byte
	if err := ParseTablesCommand(&lower, []byte(strings.ToLower(line))); err != nil || lower != want {
		t.Fatalf("lower case: %v", err)
	}
	full := strings.Repeat("00", 42)
	for name, bad := range map[string]string{
		"no prefix":             strings.Join(fields, " "),
		"no space after tables": "pattern tables" + fields[0] + " " + strings.Join(fields[1:], " "),
		"another pattern":       "pattern full",
		"four fields":           "pattern tables " + strings.Join(fields[:4], " "),
		"six fields":            line + " 00",
		"odd length":            "pattern tables " + fields[0] + "0 " + strings.Join(fields[1:], " "),
		"43 bytes":              "pattern tables " + full + "00 " + strings.Join(fields[1:], " "),
		"empty field":           "pattern tables " + fields[0] + "  " + strings.Join(fields[2:], " "),
		"non-hex":               "pattern tables g" + fields[0][1:] + " " + strings.Join(fields[1:], " "),
		"trailing space":        line + " ",
		"the old single string": "pattern tables " + strings.Repeat("00", 210),
		"nothing":               "pattern tables ",
	} {
		before := got
		if err := ParseTablesCommand(&got, []byte(bad)); err == nil {
			t.Fatalf("%s: accepted %.40q", name, bad)
		}
		if got != before {
			t.Fatalf("%s: a refused line changed the tables", name)
		}
	}
}

// The order of the firmware (PANEL-LADDER-3 item 2): a retention block, the
// gate run (n = 1 alone), the probe at the five FRS each followed by a white
// clear, the rest of the sweep, P3 followed by a white clear, a retention block
// again (the final one); no vendor reference run.
func TestLadderPlanIsTheOrderOfTheBrief(t *testing.T) {
	retention := func(final bool) []Step {
		return []Step{{Kind: StepClearBlack, Final: final}, {Kind: StepClearWhite, Final: final}, {Kind: StepHoldWhite, Final: final}, {Kind: StepHoldBlack, Final: final}, {Kind: StepClearWhite, Final: final}}
	}
	var want []Step
	want = append(want, retention(false)...)
	want = append(want, Step{Kind: StepLadder, Run: LadderRuns[0]}) // the gate: n = 1
	for _, frs := range RateFRS {
		want = append(want, Step{Kind: StepRate, FRS: frs}, Step{Kind: StepClearWhite})
	}
	for _, r := range LadderRuns[1:] {
		want = append(want, Step{Kind: StepLadder, Run: r})
	}
	want = append(want, Step{Kind: StepP3}, Step{Kind: StepClearWhite})
	want = append(want, retention(true)...)
	got := LadderPlan()
	if len(got) != len(want) {
		t.Fatalf("%d steps, want %d", len(got), len(want))
	}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("step %d = %+v, want %+v", i, got[i], want[i])
		}
	}
	if LadderRuns[0].N != 1 {
		t.Fatalf("the gate run is n = %d, want 1", LadderRuns[0].N)
	}
	// Every probe run is followed by its clear, every P3 too.
	for i, s := range got {
		if (s.Kind == StepRate || s.Kind == StepP3) && (i+1 >= len(got) || got[i+1].Kind != StepClearWhite) {
			t.Fatalf("step %d (%+v) is not followed by a white clear", i, s)
		}
	}
	for _, s := range got {
		if s.Kind > StepP3 {
			t.Fatalf("step kind %d: no vendor reference step exists in the plan", s.Kind)
		}
	}
}

// fakeRun runs RunPlan with a board that answers each drive step with low(step)
// and records what ran and every abort line.
func fakeRun(low func(Step) (int, error)) (ran []Step, aborts []int) {
	RunPlan(LadderPlan(), func(s Step) (int, error) {
		ran = append(ran, s)
		return low(s)
	}, func(lowMs int) { aborts = append(aborts, lowMs) })
	return
}

// The drive guard: a run before P3 that takes more than 2000 ms or fails stops
// every later drive run (the rest of the probe, the sweep, P3) and goes straight
// to the final retention block; the gate run is how the wrong reading of byte 0
// is caught after one run.
func TestDriveGuardStopsTheDriveAndGoesToTheFinalRetentionBlock(t *testing.T) {
	// The gate hits the 15 s timeout.
	ran, aborts := fakeRun(func(s Step) (int, error) {
		if s.Kind == StepLadder {
			return 15000, ErrBusy
		}
		return 0, nil
	})
	if len(aborts) != 1 || aborts[0] != 15000 {
		t.Fatalf("aborts %v, want one with low_ms 15000", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepRate || s.Kind == StepP3 || (s.Kind == StepLadder && s.Run != LadderRuns[0]) {
			t.Fatalf("after the gate failed, %+v still ran", s)
		}
	}
	finals := 0
	for _, s := range ran {
		if s.Final {
			finals++
		}
	}
	if finals != 5 || !ran[len(ran)-1].Final {
		t.Fatalf("%d final retention steps ran, last final %v, want all 5, last", finals, ran[len(ran)-1].Final)
	}

	// A slow run later: 2001 ms in the sweep.
	ran, aborts = fakeRun(func(s Step) (int, error) {
		if s.Kind == StepLadder && s.Run.N == 12 {
			return 2001, nil
		}
		return 300, nil
	})
	if len(aborts) != 1 || aborts[0] != 2001 {
		t.Fatalf("aborts %v, want one with 2001", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepP3 || (s.Kind == StepLadder && s.Run.N > 12) {
			t.Fatalf("after the abort at n = 12, %+v still ran", s)
		}
	}

	// The limit is exclusive: exactly 2000 ms is fine; and a probe run that fails.
	ran, aborts = fakeRun(func(s Step) (int, error) { return 2000, nil })
	if len(aborts) != 0 {
		t.Fatalf("2000 ms aborted: %v", aborts)
	}
	ran, aborts = fakeRun(func(s Step) (int, error) {
		if s.Kind == StepRate && s.FRS == 0x07 {
			return 15000, ErrBusy
		}
		return 300, nil
	})
	if len(aborts) != 1 {
		t.Fatalf("a failed probe run: aborts %v, want one", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepRate && s.FRS > 0x07 {
			t.Fatalf("the probe went on after its failure: %+v", s)
		}
	}
}

// P3 is exempt: it may run long by design (about 7.7 s), and it runs last, so
// its time aborts nothing and the final retention block follows it.
func TestP3IsExemptFromTheGuard(t *testing.T) {
	ran, aborts := fakeRun(func(s Step) (int, error) {
		if s.Kind == StepP3 {
			return 7700, nil
		}
		return 300, nil
	})
	if len(aborts) != 0 {
		t.Fatalf("P3 at 7700 ms aborted: %v", aborts)
	}
	if !ran[len(ran)-1].Final || len(ran) != len(LadderPlan()) {
		t.Fatalf("%d steps ran of %d, last final %v: want the whole plan", len(ran), len(LadderPlan()), ran[len(ran)-1].Final)
	}
	if got := string(AppendAbort(nil, 15000)); got != "ladder abort low_ms=15000\n" {
		t.Fatalf("abort line %q", got)
	}
}

// P3 is one run of the group form at n = 6 with byte 0 = 0x41.
func TestP3IsByte0x41AtN6(t *testing.T) {
	if P3Byte0 != 0x41 || P3Run != (LadderRun{6, [3]int{2, 4, 6}}) {
		t.Fatalf("P3 = byte 0 %#x, run %+v, want 0x41 and n=6 d=2,4,6", P3Byte0, P3Run)
	}
}

// The guard's table: an error aborts whatever low_ms came with it (the `err busy`
// arm the board has hit twice: a timeout, or a failure before any refresh), and a
// slow refresh without an error aborts above 2000 ms only.
func TestDriveAbortsTable(t *testing.T) {
	for _, c := range []struct {
		low   int
		err   error
		abort bool
		why   string
	}{
		{183, nil, false, "the gate run of the board"},
		{756, nil, false, "the longest sweep run"},
		{2000, nil, false, "exactly the limit"},
		{2001, nil, true, "one over the limit"},
		{15000, nil, true, "a long refresh"},
		{15000, ErrBusy, true, "the 15 s timeout"},
		{500, ErrBusy, true, "an error with a short low_ms must abort"},
		{0, ErrBusy, true, "an error before any refresh (low_ms 0)"},
		{0, ErrGreyTest, true, "any error, not only ErrBusy"},
	} {
		if got := DriveAborts(c.low, c.err); got != c.abort {
			t.Errorf("DriveAborts(%d, %v) = %v, want %v (%s)", c.low, c.err, got, c.abort, c.why)
		}
	}
}

var ErrGreyTest = errors.New("a table error")

// RunPlan stops the drive on an error whose low_ms is small, too.
func TestRunPlanAbortsOnAShortFailedRun(t *testing.T) {
	ran, aborts := fakeRun(func(s Step) (int, error) {
		if s.Kind == StepLadder && s.Run.N == 6 {
			return 400, ErrBusy
		}
		return 300, nil
	})
	if len(aborts) != 1 || aborts[0] != 400 {
		t.Fatalf("aborts %v, want one with 400", aborts)
	}
	for _, s := range ran {
		if s.Kind == StepP3 || (s.Kind == StepLadder && s.Run.N > 6) {
			t.Fatalf("after a failed run at n = 6, %+v still ran", s)
		}
	}
}
