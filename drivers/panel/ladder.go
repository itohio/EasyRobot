package panel

import (
	"errors"
)

// The grey ladder and the frame-rate probe (PANEL-GRAY-3, sections 4 and 6),
// the measurements that say whether four grey levels are possible and what
// they cost. Nothing here is a vendor table: the ladder's tables are made from
// two parameters, and the vendor's own tables, for the one reference run, only
// ever come over the serial line (ParseTablesHex).

// TableRefresh is a full refresh with the tables the caller gives: the vendor's
// full update (setup, the two planes, the five tables, the auto sequence, deep
// sleep) with the tables on 0x20–0x24 as the caller gives them (the chip reads
// 6-byte groups: see LadderTables) and the two planes as the caller fills them: old on 0x10 and new on 0x13, the two bits of the image.
// The panel powers up from off first. It returns the BUSY low time after the
// auto sequence started, in ms. It allocates nothing.
func (b Boot) TableRefresh(d *SSD1683, s Setup, t *[5][42]byte, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	b.powerUp(false)
	b.Restore()
	return d.tableRefresh(s, t, old, new)
}

func (d *SSD1683) tableRefresh(s Setup, t *[5][42]byte, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	if err := d.waitHigh(resetTimeoutMs); err != nil {
		return 0, err
	}
	d.setupWith(vcomIntervalFull, s)
	d.writeRAM(cmdDataOld, old)
	d.writeRAM(cmdDataNew, new)
	d.writeTables(t)
	d.command(cmdAutoSequence, checkA5)
	refreshLowMs, err = d.waitPulse(refreshTimeoutMs)
	d.command(cmdDeepSleep, checkA5)
	return refreshLowMs, err
}

// FourGrey is a four-grey full refresh: TableRefresh with the setup every
// update sends. Each pixel's two bits, (old, new), with 1 white, choose the
// table by the colour of each: (1,1) the WW table 0x21, (1,0) WB 0x23, (0,1) BW
// 0x22, (0,0) BB 0x24 (white (1,1), light grey (1,0), dark grey (0,1), black
// (0,0) in the four-grey Picture's convention, which the ladder's bands use).
func (b Boot) FourGrey(d *SSD1683, t *[5][42]byte, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	return b.TableRefresh(d, DefaultSetup, t, old, new)
}

// GreyRefresh is FourGrey as the function the demo's Show.Grey takes: the five
// tables, the two planes, one refresh, and an error. Merging the four-grey
// Picture is then `show.Grey = boot.GreyRefresh(&display)` (and a full refresh
// powers the panel off, so a FastUpdater in use must be Reset before it).
func (b Boot) GreyRefresh(d *SSD1683) func(tables *[5][42]byte, planeOld, planeNew func(y int, dst []byte)) error {
	return func(tables *[5][42]byte, planeOld, planeNew func(y int, dst []byte)) error {
		_, err := b.FourGrey(d, tables, planeOld, planeNew)
		return err
	}
}

// RateRun is one frame-rate probe run: a refresh whose five tables are the
// same one phase of VDH for 12 frames (RateTables) with the PLL byte frs and the
// panel setting of one byte (psr 1) or two (psr 2, as every update sends).
func (b Boot) RateRun(d *SSD1683, psr int, frs byte, old, new func(y int, dst []byte)) (refreshLowMs int, err error) {
	s := Setup{Panel: DefaultSetup.Panel[:psr], FRS: frs}
	return b.TableRefresh(d, s, &RateTables, old, new)
}

// RateTables are the probe's tables in the shipped form: one VDH phase of 12
// frames (byte 0 = 0x01, then 0x4C, repeat 1), the same five in every run. The
// chip plays 12 frames of one-way drive, so every run is followed by a white
// clear (LadderPlan).
var RateTables = func() (t [5][42]byte) {
	for i := range t {
		t[i] = [42]byte{0x01, 0x40 | 12, 0, 0, 0, 1}
	}
	return
}()

// RateFRS are the probe's PLL settings: 50 Hz (the default), 60, 80, 100 and
// 200 Hz (UC8179 R30H).
var RateFRS = []byte{0x06, 0x07, 0x09, 0x0B, 0x0F}

// A LadderRun is one run of the grey ladder: n frames in all, and the frames of
// drive d1, d2, d3 that bands B, C and D get.
type LadderRun struct {
	N int
	D [3]int
}

// LadderRuns is PANEL-GRAY-6's short sweep: n = 1, 3, 6, 12, 18, 24, 30 with
// d = n/3, 2n/3 and n (rounded down), then the two discriminating runs at n = 30
// that are not the sweep's own (0,0,0 and 30,30,30; the third, 10,20,30, is the
// sweep's n = 30). Every run is under a second at FRS 0x09.
var LadderRuns = []LadderRun{
	{1, [3]int{0, 0, 1}}, {3, [3]int{1, 2, 3}}, {6, [3]int{2, 4, 6}}, {12, [3]int{4, 8, 12}},
	{18, [3]int{6, 12, 18}}, {24, [3]int{8, 16, 24}}, {30, [3]int{10, 20, 30}},
	{30, [3]int{0, 0, 0}}, {30, [3]int{30, 30, 30}},
}

// LadderTables makes the five tables of one ladder run, 0x20 to 0x24, in the
// shipped form (PANEL-GRAY-6, section 3): a byte 0 of 0x01 makes the chip read
// the rest as packed phases, level in bits 7–6 (01 VDH), frames in bits 5–0, one
// frame each, byte 5 the repeat. The VCOM table and the WW table (band A, no
// drive) are `01 n 00 00 00 01`: GND for n frames. The WB, BW and BB tables
// (bands B, C, D) are `01 (0x40|d) (n-d) 00 00 01`: VDH for d frames, then GND
// for the rest; with d = 0 the drive is none and the table is `01 n 00 00 00 01`.
// All five play n frames, so the refresh is n frames long whatever the drive.
// n is 1 to 63 and d is 0 to n: the field is 6 bits, and a d of 64 or more would
// carry into the level bits and be another level.
func LadderTables(n, d1, d2, d3 int) (t [5][42]byte, err error) {
	if n < 1 || n > 63 {
		return t, errors.New("panel: ladder n must be 1 to 63 frames")
	}
	for _, d := range [3]int{d1, d2, d3} {
		if d < 0 || d > n {
			return t, errors.New("panel: ladder d must be 0 to n frames")
		}
	}
	idle := [42]byte{0x01, byte(n), 0, 0, 0, 1}
	drive := func(d int) [42]byte {
		if d == 0 {
			return idle
		}
		return [42]byte{0x01, 0x40 | byte(d), byte(n - d), 0, 0, 1}
	}
	t[0] = idle      // 0x20 VCOM
	t[1] = idle      // 0x21 WW: band A
	t[2] = drive(d2) // 0x22 BW: band C
	t[3] = drive(d1) // 0x23 WB: band B
	t[4] = drive(d3) // 0x24 BB: band D
	return t, nil
}

// LadderGroupTables makes the same five tables in the group form with the level
// byte byte0 on each: `byte0 d (n-d) 00 00 01` for the drive tables and
// `byte0 n 00 00 00 01` for VCOM, WW and d = 0, the counts 8 bits. It is P3
// (PANEL-GRAY-6): with a byte0 of 0x41 the low two bits are 01; if the chip
// reads the whole byte it reads groups, whose counts are about 100 frames each.
func LadderGroupTables(byte0 byte, n, d1, d2, d3 int) (t [5][42]byte, err error) {
	if n < 1 || n > 255 {
		return t, errors.New("panel: ladder n must be 1 to 255 counts")
	}
	for _, d := range [3]int{d1, d2, d3} {
		if d < 0 || d > n {
			return t, errors.New("panel: ladder d must be 0 to n counts")
		}
	}
	idle := [42]byte{byte0, byte(n), 0, 0, 0, 1}
	drive := func(d int) [42]byte {
		if d == 0 {
			return idle
		}
		return [42]byte{byte0, byte(d), byte(n - d), 0, 0, 1}
	}
	t[0], t[1] = idle, idle
	t[2], t[3], t[4] = drive(d2), drive(d1), drive(d3)
	return t, nil
}

// PredictedLowMs is the prediction for a refresh of n table frames at FRS 0x09,
// corrected by verify (PANEL-GRAY-6): a table plays n + 2 frames (the leading 01
// and the repeat byte are one frame each) and the zero-drive baseline is about
// 164 ms, so low_ms ≈ 189 + 12.6 n, to the nearest ms (±15 ms). The drive is
// still exactly d frames.
func PredictedLowMs(n int) int { return (1890 + 126*n + 5) / 10 }

// Byte columns of the ladder page (8 px each): the white reference strip x 0–39,
// band A x 40–119, B x 120–199, C x 200–279, D x 280–359, the black strip
// x 360–399.
const (
	ladderB = 15
	ladderC = 25
	ladderD = 35
	ladderE = 45
)

// LadderPlanes returns the two planes' row, the same for every row: the old
// plane (0x10) and the new plane (0x13) as raw bits, in the pair convention of
// the four-grey Picture (er-host's Show.Grey): bit 1 is white, and a pixel's
// pair (old, new) is white (1,1), light grey (1,0), dark grey (0,1), black
// (0,0), the first letter of the table it picks being the old bit's colour and
// the second the new bit's: (1,1) WW 0x21, (1,0) WB 0x23, (0,1) BW 0x22, (0,0)
// BB 0x24. Band A x 40–119 is white (1,1), B x 120–199 light (1,0), C x 200–279
// dark (0,1), D x 280–359 black (0,0). The two reference strips, x 0–39 and
// x 360–399, are in band A's pair (1,1): its table drives nothing, so the strips
// stay as the page before drew them (white, black) whatever the pair says.
func LadderPlanes() (old, new [RowBytes]byte) {
	for col := range RowBytes {
		bandB, bandC, bandD := col >= ladderB && col < ladderC, col >= ladderC && col < ladderD, col >= ladderD && col < ladderE
		if !bandC && !bandD { // white and light: the old bit is 1
			old[col] = 0xFF
		}
		if !bandB && !bandD { // white and dark: the new bit is 1
			new[col] = 0xFF
		}
	}
	return
}

// LadderBaseRow fills row y of the page that precedes every ladder run: white
// with a black reference strip at x 360–399 (bit 1 white), drawn by a plain
// 1-bit full update.
func LadderBaseRow(_ int, dst []byte) {
	for col := range dst {
		dst[col] = 0xFF
		if col >= ladderE {
			dst[col] = 0x00
		}
	}
}

// LadderPlaneRows returns the row callbacks of LadderPlanes, ready for
// FourGrey: they copy a row built once, so no row is computed on the board.
func LadderPlaneRows() (old, new func(y int, dst []byte)) {
	o, n := LadderPlanes()
	return func(_ int, dst []byte) { copy(dst, o[:]) }, func(_ int, dst []byte) { copy(dst, n[:]) }
}

var errTablesCmd = errors.New("panel: pattern tables needs five hex fields, 1 to 42 bytes each")

// ParseTablesCommand reads the line `pattern tables <h20> <h21> <h22> <h23>
// <h24>`: five hex fields (upper or lower case) separated by single spaces, the
// tables 0x20–0x24 in that order, each at its own length of 1 to 42 bytes, the
// rest of its 42 bytes zero. It is how the reference run gets the vendor's
// tables: over the serial line, never compiled in (licence: see
// vendor_licence_test.go). A refused line leaves dst as it was. It allocates
// nothing.
func ParseTablesCommand(dst *[5][42]byte, line []byte) error {
	const prefix = "pattern tables "
	if len(line) < len(prefix) || string(line[:len(prefix)]) != prefix {
		return errTablesCmd
	}
	rest := line[len(prefix):]
	var out [5][42]byte
	for i := range out {
		end := 0
		for end < len(rest) && rest[end] != ' ' {
			end++
		}
		field := rest[:end]
		if len(field) == 0 || len(field)%2 != 0 || len(field) > 2*42 {
			return errTablesCmd
		}
		for j := 0; j < len(field); j += 2 {
			hi, lo := hexDigit(field[j]), hexDigit(field[j+1])
			if hi < 0 || lo < 0 {
				return errTablesCmd
			}
			out[i][j/2] = byte(hi<<4 | lo)
		}
		if i < len(out)-1 {
			if end == len(rest) {
				return errTablesCmd // fewer than five fields
			}
			rest = rest[end+1:]
		} else if end != len(rest) {
			return errTablesCmd // more than five fields, or a trailing space
		}
	}
	*dst = out
	return nil
}

func hexDigit(c byte) int {
	switch {
	case c >= '0' && c <= '9':
		return int(c - '0')
	case c >= 'a' && c <= 'f':
		return int(c-'a') + 10
	case c >= 'A' && c <= 'F':
		return int(c-'A') + 10
	}
	return -1
}

// The serial lines, newline included:
//
//	ladder n=<n> d=<d1>,<d2>,<d3> start t=<ms>
//	ok ladder low_ms=<n> frames=<n> d=<d1>,<d2>,<d3>
//	ok rate low_ms=<n> frs=0x<hex> psr=<1|2>
//	ladder retention white|black t=<ms>
//	ladder abort low_ms=<n>
//	ladder p3 byte0=0x<hex> n=<n> d=<d1>,<d2>,<d3> start t=<ms>
//	ok p3 low_ms=<n> byte0=0x<hex> n=<n>
//	err busy low_ms=<n>

// AppendLadderStart appends the line printed before a run's ladder update.
func AppendLadderStart(dst []byte, r LadderRun, t uint32) []byte {
	dst = append(dst, "ladder n="...)
	dst = appendUint(dst, uint(r.N))
	dst = appendD(append(dst, " d="...), r)
	dst = append(dst, " start t="...)
	dst = appendUint(dst, uint(t))
	return append(dst, '\n')
}

// AppendLadderOK appends a run's answer, or err busy.
func AppendLadderOK(dst []byte, r LadderRun, lowMs int, err error) []byte {
	if err != nil {
		return appendBusy(dst, lowMs)
	}
	dst = append(dst, "ok ladder low_ms="...)
	dst = appendUint(dst, uint(lowMs))
	dst = append(dst, " frames="...)
	dst = appendUint(dst, uint(r.N))
	dst = appendD(append(dst, " d="...), r)
	return append(dst, '\n')
}

// AppendRateOK appends a probe run's answer, or err busy.
func AppendRateOK(dst []byte, lowMs int, frs byte, psr int, err error) []byte {
	if err != nil {
		return appendBusy(dst, lowMs)
	}
	const hex = "0123456789ABCDEF"
	dst = append(dst, "ok rate low_ms="...)
	dst = appendUint(dst, uint(lowMs))
	dst = append(dst, " frs=0x"...)
	dst = append(dst, hex[frs>>4], hex[frs&15])
	dst = append(dst, " psr="...)
	dst = appendUint(dst, uint(psr))
	return append(dst, '\n')
}

// AppendAbort appends the line printed when the drive guard stops the run.
func AppendAbort(dst []byte, lowMs int) []byte {
	dst = append(dst, "ladder abort low_ms="...)
	dst = appendUint(dst, uint(lowMs))
	return append(dst, '\n')
}

// AppendRetention appends the line printed before a retention page is held:
// what is white or black.
func AppendRetention(dst []byte, what string, t uint32) []byte {
	dst = append(dst, "ladder retention "...)
	dst = append(dst, what...)
	dst = append(dst, " t="...)
	dst = appendUint(dst, uint(t))
	return append(dst, '\n')
}

// AppendP3Start appends the line printed before the P3 update.
func AppendP3Start(dst []byte, byte0 byte, r LadderRun, t uint32) []byte {
	dst = append(dst, "ladder p3 byte0=0x"...)
	dst = appendHexByte(dst, byte0)
	dst = append(dst, " n="...)
	dst = appendUint(dst, uint(r.N))
	dst = appendD(append(dst, " d="...), r)
	dst = append(dst, " start t="...)
	dst = appendUint(dst, uint(t))
	return append(dst, '\n')
}

// AppendP3OK appends P3's answer, or err busy.
func AppendP3OK(dst []byte, lowMs int, byte0 byte, n int, err error) []byte {
	if err != nil {
		return appendBusy(dst, lowMs)
	}
	dst = append(dst, "ok p3 low_ms="...)
	dst = appendUint(dst, uint(lowMs))
	dst = append(dst, " byte0=0x"...)
	dst = appendHexByte(dst, byte0)
	dst = append(dst, " n="...)
	dst = appendUint(dst, uint(n))
	return append(dst, '\n')
}

func appendHexByte(dst []byte, b byte) []byte {
	const hex = "0123456789ABCDEF"
	return append(dst, hex[b>>4], hex[b&15])
}

func appendBusy(dst []byte, lowMs int) []byte {
	dst = append(dst, "err busy low_ms="...)
	dst = appendUint(dst, uint(lowMs))
	return append(dst, '\n')
}

func appendD(dst []byte, r LadderRun) []byte {
	for i, d := range r.D {
		if i > 0 {
			dst = append(dst, ',')
		}
		dst = appendUint(dst, uint(d))
	}
	return dst
}
