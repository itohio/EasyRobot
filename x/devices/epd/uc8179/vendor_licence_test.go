package uc8179_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/ladder"
)

// The reference run of cmd/ladder needs the vendor's four-grey tables (GxEPD2_4G,
// GPL-3.0; EasyRobot is MIT). They are never in the source tree, in any
// encoding: they live in the evidence directory, outside the repository, and
// reach the board over the serial line (`pattern tables <hex>`).
//
// TestNoSourceHasTheVendorTables looks for them in every file of the repository,
// in three layouts of the evidence file (PANEL-GRAY-3/vendor-4g-tables.hex):
//   - the vendor's ORIGINAL group bytes (the one bare line, 5 × 42 bytes, and the
//     commented per-table `pattern tables <id> <hex>` lines, VCOM at its full 44):
//     any run of minRun or more consecutive bytes of a table, with no entropy
//     filter (a row such as 00 0A 00 00 00 01 counts), except the runs that are
//     also a window of one of our own generated tables (ownWindow, listed there);
//   - the retracted section 1 (the same values in the one-byte-a-phase packing,
//     a commented 420-character line): runs of minRun bytes with at least four
//     distinct values and four bytes of 0x10 or more (windows);
// each as a hex string (upper or lower case, any separators, with or without 0x)
// and as a list of numbers, hex or decimal. It needs the evidence file; without
// it, it says so and stops (the detector itself is tested below, with tables of
// our own, and always runs).

// vendorTablesEnv names the evidence file, outside the repository: no default
// path. Unset, the tests that need it skip and say so.
const vendorTablesEnv = "EASYROBOT_VENDOR_TABLES"

// vendorTablesPath is the evidence file named by the environment, if any.
func vendorTablesPath() (string, bool) {
	p := os.Getenv(vendorTablesEnv)
	return p, p != ""
}

// minRun is the shortest run of table bytes that counts as a copy (verify's
// range for PANEL-GRAY-3 is 6 to 8).
const minRun = 6

var numberTokens = regexp.MustCompile(`0[xX][0-9a-fA-F]+|[0-9]+`)

// windows returns every run of minRun consecutive bytes of the tables that is
// not trivially common: at least four distinct values and at least four bytes of
// 0x10 or more, so a run of zeros, of small numbers (a counter, a date) or of our
// own 0x4C, 0, 0 phases is not a copy.
func windows(tables [5][42]byte) [][]byte {
	var out [][]byte
	for _, tbl := range tables {
		for i := 0; i+minRun <= len(tbl); i++ {
			w := tbl[i : i+minRun]
			seen, big := map[byte]bool{}, 0
			for _, b := range w {
				seen[b] = true
				if b >= 0x10 {
					big++
				}
			}
			if len(seen) >= 4 && big >= 4 {
				out = append(out, w)
			}
		}
	}
	return out
}

// containsTables reports a run of the tables in text, in the first encoding that
// finds one ("" if none): hex digits with every other character dropped, or the
// sequence of the numbers in text read as hex tokens (0x..) and decimals.
func containsTables(text string, tables [5][42]byte) string {
	lower := strings.ToLower(text)
	stripped := strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' || r >= 'a' && r <= 'f' {
			return r
		}
		return -1
	}, strings.ReplaceAll(lower, "0x", ""))
	var nums []int
	for _, tok := range numberTokens.FindAllString(text, -1) {
		if v, err := strconv.ParseInt(tok, 0, 32); err == nil {
			nums = append(nums, int(v))
		}
	}
	for _, w := range windows(tables) {
		const digits = "0123456789abcdef"
		var h strings.Builder
		for _, b := range w {
			h.WriteByte(digits[b>>4])
			h.WriteByte(digits[b&15])
		}
		if strings.Contains(stripped, h.String()) {
			return "hex digits " + h.String()
		}
		for i := 0; i+len(w) <= len(nums); i++ {
			match := true
			for j, b := range w {
				if nums[i+j] != int(b) {
					match = false
					break
				}
			}
			if match {
				return "number list at token " + strconv.Itoa(i)
			}
		}
	}
	return ""
}

// The detector finds a run of the tables however a source spells it, and does
// not take our own tables or ordinary code for one. The tables here are made up.
func TestDetectorFindsATableInAnyEncoding(t *testing.T) {
	var tb [5][42]byte
	copy(tb[0][:], []byte{0x0B, 0x5A, 0x95, 0x15, 0x14, 0x0B, 0x02})
	copy(tb[1][:], []byte{0x4B, 0x95, 0x55, 0x15, 0x4B, 0x95})
	for name, src := range map[string]string{
		"hex string":        `const t = "0B5A9515140B02"`,
		"lower case":        `x := "0b5a9515140b02"`,
		"spaced hex":        "0B 5A 95 15 14 0B 02",
		"0x list":           "{0x0B, 0x5A, 0x95, 0x15, 0x14, 0x0B, 0x02}",
		"0x list lower":     "[]byte{0x0b,0x5a,0x95,0x15,0x14,0x0b,0x02}",
		"decimal list":      "{11, 90, 149, 21, 20, 11, 2}",
		"split over lines":  "0x0B, 0x5A,\n\t0x95, 0x15,\n\t0x14, 0x0B,\n\t0x02",
		"second table only": "0x4B, 0x95, 0x55, 0x15, 0x4B, 0x95",
		"in a comment":      "// 0B 5A 95 15 14 0B",
	} {
		if containsTables(src, tb) == "" {
			t.Errorf("%s: not detected in %q", name, src)
		}
	}
	for name, src := range map[string]string{
		"our own table":    "t[0][0] = 0x40 | 12\nt[1] = 0x00 | 30",
		"five bytes only":  "0x0B, 0x5A, 0x95, 0x15, 0x14",
		"other bytes":      "0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07",
		"zeros":            "0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00",
		"prose with dates": "2026-11-26 15:17:05 the tables are built from n and d",
	} {
		if got := containsTables(src, tb); got != "" {
			t.Errorf("%s: wrongly detected (%s) in %q", name, got, src)
		}
	}
}

// vendorSet is what the evidence file holds: section 1 (retracted, old packing)
// and the original group streams.
type vendorSet struct {
	retracted [5][42]byte // a commented line of 420 hex characters
	hasOld    bool
	original  [][]byte // each table's original bytes, as the file gives them
}

// hexBytes decodes an even-length hex string, or reports false.
func hexBytes(h string) ([]byte, bool) {
	if len(h)%2 != 0 {
		return nil, false
	}
	out := make([]byte, len(h)/2)
	for i := range out {
		hi, lo := hexDigit(h[2*i]), hexDigit(h[2*i+1])
		if hi < 0 || lo < 0 {
			return nil, false
		}
		out[i] = byte(hi<<4 | lo)
	}
	return out, true
}

// parseVendorSet reads the evidence file's text. The one bare line is
// `pattern tables <h20> <h21> <h22> <h23> <h24>`: the original bytes of the five
// tables, one hex field each at its own length. A commented line of 420 hex
// characters, or five commented lines of 84, is the retracted section 1;
// `# pattern tables ...` comment lines are read like the bare line.
func parseVendorSet(text string) (vendorSet, error) {
	var v vendorSet
	oldRows := 0
	tables := func(fields []string) error {
		if len(fields) != 5 {
			return errors.New("a pattern tables line must have five hex fields")
		}
		for _, f := range fields {
			b, ok := hexBytes(f)
			if !ok || len(b) == 0 {
				return errors.New("a pattern tables field is not hex")
			}
			v.original = append(v.original, b)
		}
		return nil
	}
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		commented := strings.HasPrefix(line, "#")
		body := strings.TrimSpace(strings.TrimPrefix(line, "#"))
		switch {
		case body == "":
		case strings.HasPrefix(body, "pattern tables "):
			if err := tables(strings.Fields(body)[2:]); err != nil {
				return v, err
			}
		case !commented:
			return v, errors.New("a bare line that is not a pattern tables line: " + body[:min(len(body), 20)])
		case len(body) == 5*42*2:
			if b, ok := hexBytes(body); ok {
				for i := range 5 {
					copy(v.retracted[i][:], b[i*42:(i+1)*42])
				}
				v.hasOld = true
			}
		case len(body) == 42*2: // one table of the retracted section, a comment each
			if b, ok := hexBytes(body); ok && oldRows < 5 {
				copy(v.retracted[oldRows][:], b)
				oldRows++
				v.hasOld = oldRows == 5
			}
		}
	}
	if len(v.original) == 0 {
		return v, errors.New("no original group bytes in the evidence file")
	}
	return v, nil
}

// vendorTablesSHA256 pins the evidence file. The guard reads its bytes; an edit
// to the file (a table dropped, a line uncommented, a field cut) would weaken it
// without a sound, so any change fails every test that reads it, naming the
// file. A deliberate edit of the evidence is followed by a new pin here, after
// the scan has been looked at again. A hash is not a copy of the tables.
const vendorTablesSHA256 = "ecc8cef205a6b1aed9d3132b1cd466307e82072d218a5f155669aae09777b6db"

// checkEvidenceHash reports a file whose SHA-256 is not the pinned one.
func checkEvidenceHash(data []byte) error {
	sum := sha256.Sum256(data)
	if got := hex.EncodeToString(sum[:]); got != vendorTablesSHA256 {
		return fmt.Errorf("the evidence file named by $%s has SHA-256 %s, the test pins %s: it was edited; look at the scan again, then update vendorTablesSHA256", vendorTablesEnv, got, vendorTablesSHA256)
	}
	return nil
}

// readVendorSet reads the evidence file named by $EASYROBOT_VENDOR_TABLES. With
// the variable unset it reports false (the callers skip and say so); set to a
// file that cannot be read, it fails: that is a mistake, not an absence.
func readVendorSet(t *testing.T) (vendorSet, bool) {
	path, ok := vendorTablesPath()
	if !ok {
		return vendorSet{}, false
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("$%s names %s: %v", vendorTablesEnv, path, err)
	}
	if err := checkEvidenceHash(data); err != nil {
		t.Fatal(err)
	}
	v, err := parseVendorSet(string(data))
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return v, true
}

// ownWindow reports whether the 6 bytes are a window of one of our own
// generated tables (LadderTables, LadderGroupTables, RateTables), which are one
// group [L f1 f2 0 0 1] and zeros, L 0x00, 0x01, 0x40 or 0x41 and f1, f2 any count: a run that is
// one of these is ours and is not a copy, even when the vendor's table has the
// same row. These are the only exceptions; each offset of the window into the
// table is one line.
func ownWindow(w []byte) bool {
	z := func(b ...byte) bool {
		for _, x := range b {
			if x != 0 {
				return false
			}
		}
		return true
	}
	switch {
	case (w[0] == 0x00 || w[0] == 0x01 || w[0] == 0x40 || w[0] == 0x41) && z(w[3], w[4]) && w[5] == 1: // the group itself: L f1 f2 0 0 1
		return true
	case z(w[2], w[3]) && w[4] == 1 && w[5] == 0: // f1 f2 0 0 1 0
		return true
	case z(w[1], w[2]) && w[3] == 1 && z(w[4], w[5]): // f2 0 0 1 0 0
		return true
	case z(w[0], w[1]) && w[2] == 1 && z(w[3], w[4], w[5]): // 0 0 1 0 0 0
		return true
	case w[0] == 0 && w[1] == 1 && z(w[2], w[3], w[4], w[5]): // 0 1 0 0 0 0
		return true
	}
	return w[0] == 1 && z(w[1], w[2], w[3], w[4], w[5]) // 1 0 0 0 0 0
}

// streamWindows returns every run of minRun consecutive bytes of the stream
// (its trailing zeros dropped: a zero tail is padding, not a copy) that is not
// one of our own table rows. No entropy filter: a vendor row such as
// 00 0A 00 00 00 01 is a run unless it is also ours.
func streamWindows(stream []byte) [][]byte {
	end := len(stream)
	for end > 0 && stream[end-1] == 0 {
		end--
	}
	var out [][]byte
	for i := 0; i+minRun <= end; i++ {
		if w := stream[i : i+minRun]; !ownWindow(w) {
			out = append(out, w)
		}
	}
	return out
}

// containsStream reports a run of the original stream in text, in the first
// encoding that finds one ("" if none): hex digits with every other character
// dropped, or the sequence of the numbers of text (0x tokens and decimals).
func containsStream(text string, stream []byte) string {
	return containsWindows(text, streamWindows(stream))
}

func containsWindows(text string, ws [][]byte) string {
	lower := strings.ToLower(text)
	stripped := strings.Map(func(r rune) rune {
		if r >= '0' && r <= '9' || r >= 'a' && r <= 'f' {
			return r
		}
		return -1
	}, strings.ReplaceAll(lower, "0x", ""))
	var nums []int
	for _, tok := range numberTokens.FindAllString(text, -1) {
		if v, err := strconv.ParseInt(tok, 0, 32); err == nil {
			nums = append(nums, int(v))
		}
	}
	for _, w := range ws {
		const digits = "0123456789abcdef"
		var h strings.Builder
		for _, b := range w {
			h.WriteByte(digits[b>>4])
			h.WriteByte(digits[b&15])
		}
		if strings.Contains(stripped, h.String()) {
			return "hex digits " + h.String()
		}
		for i := 0; i+len(w) <= len(nums); i++ {
			match := true
			for j, b := range w {
				if nums[i+j] != int(b) {
					match = false
					break
				}
			}
			if match {
				return "number list at token " + strconv.Itoa(i)
			}
		}
	}
	return ""
}

// The detector of the original layout finds a run of a made-up original stream
// however a source spells it, finds a single group of it that is not our shape,
// and takes our own rows for nothing.
func TestDetectorFindsAnOriginalGroupInAnyEncoding(t *testing.T) {
	// Made up: two groups of an original-layout table, not any vendor's.
	stream := []byte{0x90, 0x21, 0x17, 0x00, 0x00, 0x01, 0xA0, 0x13, 0x0B, 0x02, 0x03, 0x01, 0x40, 0x0A, 0x00, 0x00, 0x00, 0x01}
	for name, src := range map[string]string{
		"0x list, one group":    "var g = []byte{0x90, 0x21, 0x17, 0x00, 0x00, 0x01}",
		"decimal list":          "var g = []int{144, 33, 23, 0, 0, 1}",
		"hex string":            `const g = "902117000001"`,
		"two groups, 0x":        "{0x90, 0x21, 0x17, 0x00, 0x00, 0x01,\n 0xA0, 0x13, 0x0B, 0x02, 0x03, 0x01}",
		"second group, decimal": "{160, 19, 11, 2, 3, 1}",
		"across the join":       "0x00, 0x01, 0xA0, 0x13, 0x0B, 0x02", // bytes 4..9
		"lower case, no 0x":     "a0 13 0b 02 03 01",
	} {
		if containsStream(src, stream) == "" {
			t.Errorf("%s: not detected in %q", name, src)
		}
	}
	for name, src := range map[string]string{
		"our group, n=10":       "0x00, 0x0A, 0x00, 0x00, 0x00, 0x01",
		"our drive group":       "0x40, 0x14, 0x0A, 0x00, 0x00, 0x01",
		"the golden table":      "{0x40, 0x0A, 0x14, 0x00, 0x00, 0x01}, {0x00, 0x1E, 0x00, 0x00, 0x00, 0x01}",
		"five bytes of a group": "0x90, 0x21, 0x17, 0x00, 0x00",
		"a counter and a flag":  "0, 1, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6",
		"prose and a date":      "2026-11-26 15:17:05 groups of six bytes",
	} {
		if got := containsStream(src, stream); got != "" {
			t.Errorf("%s: wrongly detected (%s) in %q", name, got, src)
		}
	}
}

// The windows of a stream are the ones that are not ours: a table that is only
// our own shapes gives none, one with another level byte gives some.
func TestOwnWindowsAreTheOnlyExceptions(t *testing.T) {
	tb, _ := ladder.LadderTables(30, 10, 20, 30)
	for i := range tb {
		if ws := streamWindows(tb[i][:]); len(ws) != 0 {
			t.Fatalf("our table %#x has %d windows that are not ours: % X", 0x20+i, len(ws), ws[0])
		}
	}
	for i := range ladder.RateTables {
		if ws := streamWindows(ladder.RateTables[i][:]); len(ws) != 0 {
			t.Fatalf("our rate table %#x has windows that are not ours: % X", 0x20+i, ws[0])
		}
	}
	other := []byte{0x20, 0x0A, 0x00, 0x00, 0x00, 0x01} // level 0x20: not ours (and not a vendor row)
	if ws := streamWindows(other); len(ws) != 1 {
		t.Fatalf("a group with level 0x20 gives %d windows, want 1", len(ws))
	}
}

func readVendorTables(t *testing.T) ([5][42]byte, bool) {
	v, ok := readVendorSet(t)
	return v.retracted, ok && v.hasOld
}

// With the evidence file, a made-up copy of the vendor's own group as a 0x list
// and as decimals, in text, is found, for every table; the file itself, as
// parsed, has the original streams and the retracted section.
func TestDetectorFindsThePlantedVendorGroups(t *testing.T) {
	v, ok := readVendorSet(t)
	if !ok {
		t.Skipf("$%s is not set", vendorTablesEnv)
	}
	if len(v.original) < 5 {
		t.Fatalf("%d original streams, want at least 5", len(v.original))
	}
	for i, stream := range v.original {
		ws := streamWindows(stream)
		if len(ws) == 0 {
			t.Fatalf("stream %d gives no windows", i)
		}
		w := ws[0] // a run of 6 bytes of the stream, as a group is pasted
		var hex, dec strings.Builder
		for j, b := range w {
			if j > 0 {
				hex.WriteString(", ")
				dec.WriteString(", ")
			}
			hex.WriteString("0x" + string("0123456789ABCDEF"[b>>4]) + string("0123456789ABCDEF"[b&15]))
			dec.WriteString(strconv.Itoa(int(b)))
		}
		for what, src := range map[string]string{"0x list": "var g = []byte{" + hex.String() + "}", "decimals": "var g = []int{" + dec.String() + "}"} {
			if containsStream(src, stream) == "" {
				t.Errorf("stream %d: a planted run as %s was not found: %q", i, what, src)
			}
		}
	}
}

// knownHits are the runs of the original stream that a file holds by chance,
// file (slash path under the repository root) to run (6 bytes as hex) and why.
// There is no entropy filter on the original stream, so a vendor row of mostly
// zeros can be somebody else's bytes: the frame header dump of the camera
// package's documentation is the only one in the tree today.
var knownHits = map[string]struct{ run, why string }{
	"x/devices/camera/frame/doc.go":               {"000001001400", "ERIM frame header bytes `00 00 01 00 14 00` in a hex dump (height and width fields)"},
	"x/devices/camera/frame/golden_test.go":       {"000001001400", "the same ERIM frame header bytes in its golden header"},
	"x/devices/epd/uc8179/vendor_licence_test.go": {"000001001400", "this file's fixtures spell our own table rows (00 .. 00 00 00 01) next to each other; the run is a coincidence of adjacent literals"},
}

// without drops from ws the windows whose hex is run.
func without(ws [][]byte, run string) [][]byte {
	var out [][]byte
	for _, w := range ws {
		if fmt.Sprintf("%x", w) != run {
			out = append(out, w)
		}
	}
	return out
}

func TestNoSourceHasTheVendorTables(t *testing.T) {
	v, ok := readVendorSet(t)
	if !ok {
		t.Skipf("$%s is not set: the repository cannot be checked against the vendor tables (set it to the evidence file)", vendorTablesEnv)
	}
	if !v.hasOld {
		t.Error("the retracted section 1 (five commented lines of 84 hex characters) is not in the evidence file: the old-packing scan has nothing to look for")
	} else if len(windows(v.retracted)) == 0 {
		t.Fatal("the retracted tables give no windows to look for")
	}
	var streamW [][][]byte
	for _, s := range v.original {
		streamW = append(streamW, streamWindows(s))
	}
	root := filepath.Join("..", "..", "..", "..")
	checked := 0
	err := filepath.WalkDir(root, func(path string, e fs.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if e.IsDir() {
			if e.Name() == ".git" || e.Name() == "node_modules" {
				return fs.SkipDir
			}
			return nil
		}
		info, err := e.Info()
		if err != nil || !info.Mode().IsRegular() || info.Size() > 4<<20 {
			return nil
		}
		data, err := os.ReadFile(path)
		if err != nil || bytes.IndexByte(data, 0) >= 0 { // unreadable or binary
			return nil
		}
		checked++
		text := string(data)
		if v.hasOld {
			if got := containsTables(text, v.retracted); got != "" {
				t.Errorf("%s holds a run of the retracted vendor tables (%s)", path, got)
			}
		}
		known, isKnown := knownHits[strings.TrimPrefix(filepath.ToSlash(path), "../../../../")]
		for i, ws := range streamW {
			if isKnown {
				ws = without(ws, known.run)
			}
			if got := containsWindows(text, ws); got != "" {
				t.Errorf("%s holds a run of the vendor's original table %d (%s)", path, i, got)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatal(err)
	}
	if checked < 50 {
		t.Fatalf("only %d source files checked under %s", checked, root)
	}
}

// The 24-byte non-zero head of each original table, pasted whole as a hex
// string, a 0x list or a decimal list, is found for every table (the form
// easyrobot asked for: an exact sequence, no entropy filter).
func TestDetectorFindsEachTablesHeadPasted(t *testing.T) {
	v, ok := readVendorSet(t)
	if !ok {
		t.Skipf("$%s is not set", vendorTablesEnv)
	}
	for i, stream := range v.original {
		head := stream
		if len(head) > 24 {
			head = head[:24]
		}
		var x, d []string
		for _, b := range head {
			x = append(x, "0x"+string("0123456789ABCDEF"[b>>4])+string("0123456789ABCDEF"[b&15]))
			d = append(d, strconv.Itoa(int(b)))
		}
		hexStr := ""
		for _, b := range head {
			hexStr += string("0123456789abcdef"[b>>4]) + string("0123456789abcdef"[b&15])
		}
		for what, src := range map[string]string{
			"hex string": `const head = "` + hexStr + `"`,
			"0x list":    "var head = []byte{" + strings.Join(x, ", ") + "}",
			"decimals":   "var head = []int{" + strings.Join(d, ", ") + "}",
		} {
			if containsStream(src, stream) == "" {
				t.Errorf("table %d: the pasted head as %s is not found", i, what)
			}
		}
	}
}

// An edit of the evidence file, even one byte or a comment, fails the pin and
// names the file; the unedited file passes. (With the file absent the test
// stops, like the others.)
func TestEvidenceFileIsPinned(t *testing.T) {
	path, ok := vendorTablesPath()
	if !ok {
		t.Skipf("$%s is not set", vendorTablesEnv)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("$%s names %s: %v", vendorTablesEnv, path, err)
	}
	if err := checkEvidenceHash(data); err != nil {
		t.Fatal(err)
	}
	edited := append(append([]byte{}, data...), '#', '\n') // a comment added
	err = checkEvidenceHash(edited)
	if err == nil || !strings.Contains(err.Error(), vendorTablesEnv) {
		t.Fatalf("an edited evidence file gave %v, want an error naming $%s", err, vendorTablesEnv)
	}
	changed := append([]byte{}, data...)
	changed[len(changed)/2] ^= 1 // one bit
	if checkEvidenceHash(changed) == nil {
		t.Fatal("a one-bit change passed the pin")
	}
}

// The evidence file is found through $EASYROBOT_VENDOR_TABLES, with no default
// path; unset, the tests that need it skip and say so.
func TestVendorTablesPathComesFromTheEnvironment(t *testing.T) {
	t.Setenv("EASYROBOT_VENDOR_TABLES", "")
	if p, ok := vendorTablesPath(); ok || p != "" {
		t.Fatalf("vendorTablesPath unset = %q, %v; want no path", p, ok)
	}
	t.Setenv("EASYROBOT_VENDOR_TABLES", "/some/where.hex")
	if p, ok := vendorTablesPath(); !ok || p != "/some/where.hex" {
		t.Fatalf("vendorTablesPath = %q, %v", p, ok)
	}
}

// hexDigit is the value of one hex digit, or -1 (the ladder's own is private).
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
