package ladder

import (
	"bytes"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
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

// The prediction: the header and the repeat byte are not frames, so a table of n
// phase frames takes low_ms = 163 + 19.8 n at FRS 0x09, to the nearest ms: 183,
// 222, 282, 401, 519, 638 and 757 for n = 1, 3, 6, 12, 18, 24 and 30. (Verify's
// earlier "n + 2 frames" form, 189 + 12.6 n, counted them and was fitted to the
// right times through the wrong model.)
func TestLadderPredictedLowMs(t *testing.T) {
	for n, want := range map[int]int{1: 183, 3: 222, 6: 282, 12: 401, 18: 519, 24: 638, 30: 757, 63: 1410} {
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
	var row [uc8179.RowBytes]byte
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
		{string(AppendLadderOK(nil, LadderRun{6, [3]int{2, 4, 6}}, 3, uc8179.ErrBusy)), "err busy low_ms=3\n"},
		{string(AppendRateOK(nil, 283, 0x06, 2, nil)), "ok rate low_ms=283 frs=0x06 psr=2\n"},
		{string(AppendRateOK(nil, 103, 0x0F, 1, nil)), "ok rate low_ms=103 frs=0x0F psr=1\n"},
		{string(AppendRateOK(nil, 0, 0x09, 2, uc8179.ErrBusy)), "err busy low_ms=0\n"},
		{string(AppendRetention(nil, "white", 4242)), "ladder retention white t=4242\n"},
		{string(AppendRetention(nil, "black", 99)), "ladder retention black t=99\n"},
		{string(AppendP3Start(nil, 0x41, LadderRun{6, [3]int{2, 4, 6}}, 777)), "ladder p3 byte0=0x41 n=6 d=2,4,6 start t=777\n"},
		{string(AppendP3OK(nil, 7741, 0x41, 6, nil)), "ok p3 low_ms=7741 byte0=0x41 n=6\n"},
		{string(AppendP3OK(nil, 15000, 0x41, 6, uc8179.ErrBusy)), "err busy low_ms=15000\n"},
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

// The rate probe's setup: arm A sends the two panel-setting bytes as today,
// arm B one; the PLL byte is the one asked for.
func TestRateRunSetup(t *testing.T) {
	for _, c := range []struct {
		psr  int
		frs  byte
		want []byte
	}{{2, 0x0B, []byte{0x3F, 0x4D}}, {1, 0x0F, []byte{0x3F}}} {
		_, boot, d, w, _, _ := bootFullFrameBoard(t, postResetLowReads)
		w.LowAfter = map[byte]int{0x17: 163}
		white := func(y int, dst []byte) { uc8179.WhiteRow(y, dst) }
		w.Cmds, w.Data = nil, nil
		low, err := RateRun(boot, d, c.psr, c.frs, white, white)
		if err != nil || low != 163 {
			t.Fatalf("RateRun = %d, %v", low, err)
		}
		for i, cmd := range w.Cmds {
			switch cmd {
			case 0x00:
				if !bytes.Equal(w.Data[i], c.want) {
					t.Fatalf("psr=%d: panel setting % X, want % X", c.psr, w.Data[i], c.want)
				}
			case 0x30:
				if !bytes.Equal(w.Data[i], []byte{c.frs}) {
					t.Fatalf("PLL byte % X, want %02X", w.Data[i], c.frs)
				}
			case 0x20, 0x21, 0x22, 0x23, 0x24:
				if !bytes.Equal(w.Data[i][:6], []byte{0x01, 0x4C, 0, 0, 0, 0x01}) {
					t.Fatalf("table %#x starts % X, want the 12-frame VDH phase 01 4C 00 00 00 01", cmd, w.Data[i][:6])
				}
			}
		}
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
