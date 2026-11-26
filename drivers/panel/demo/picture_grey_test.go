package demo

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// greyLevelOf is the level of the pair (oldBit, newBit): the inverse of the
// one table greyPair.
func greyLevelOf(o, n byte) int {
	for lvl, p := range greyPair {
		if p[0] == o && p[1] == n {
			return lvl
		}
	}
	return -1
}

// greyShade is how a level is drawn in the PNG: white, two greys, black.
var greyShade = [4]uint8{255, 170, 85, 0}

// greyFrame reads both planes of the scene through GreyRow, rows in order, and
// returns the 400×300 levels.
func greyFrame(t testing.TB, ramp bool) []uint8 {
	t.Helper()
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(ScenePicture)
	r.SetRamp(ramp)
	var a, b [RowBytes]byte
	lv := make([]uint8, Width*Height)
	for y := range Height {
		r.GreyRow(0, y, a[:])
		r.GreyRow(1, y, b[:])
		for x := range Width {
			o, n := a[x/8]>>(7-x%8)&1, b[x/8]>>(7-x%8)&1
			l := greyLevelOf(o, n)
			if l < 0 {
				t.Fatalf("(%d,%d): pair (%d,%d) is no level", x, y, o, n)
			}
			lv[y*Width+x] = uint8(l)
		}
	}
	return lv
}

func levelsPNG(lv []uint8) []byte {
	img := image.NewGray(image.Rect(0, 0, Width, Height))
	for i, l := range lv {
		img.SetGray(i%Width, i/Width, color.Gray{Y: greyShade[l]})
	}
	var out bytes.Buffer
	if err := png.Encode(&out, img); err != nil {
		panic(err)
	}
	return out.Bytes()
}

func levelsFromPNG(t testing.TB, data []byte) []uint8 {
	t.Helper()
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if b := img.Bounds(); b.Dx() != Width || b.Dy() != Height {
		t.Fatalf("golden is %dx%d", b.Dx(), b.Dy())
	}
	lv := make([]uint8, Width*Height)
	for i := range lv {
		g := color.GrayModel.Convert(img.At(i%Width, i/Width)).(color.Gray).Y
		for l, s := range greyShade {
			if s == g {
				lv[i] = uint8(l)
			}
		}
	}
	return lv
}

func TestFourGreyPicturePlanesAreFifteenThousandBytesEach(t *testing.T) {
	if len(pictureGreyOld) != 15000 || len(pictureGreyNew) != 15000 {
		t.Fatalf("planes are %d and %d bytes, want 15000 each", len(pictureGreyOld), len(pictureGreyNew))
	}
}

func TestFourGreyPictureMatchesItsGoldens(t *testing.T) {
	for _, g := range []struct {
		name string
		ramp bool
	}{{"scene3-grey.png", false}, {"scene3-grey-ramp.png", true}} {
		path := filepath.Join("testdata", g.name)
		got := greyFrame(t, g.ramp)
		if os.Getenv("DEMO_UPDATE_GOLDEN") != "" {
			if err := os.WriteFile(path, levelsPNG(got), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("golden %s: %v", path, err)
		}
		if want := levelsFromPNG(t, data); !bytes.Equal(got, want) {
			d := 0
			for i := range got {
				if got[i] != want[i] {
					d++
				}
			}
			t.Fatalf("%s: differs from %s in %d pixels", g.name, path, d)
		}
	}
}

func TestFourGreyHistogramHasAllFourLevels(t *testing.T) {
	var n [4]int
	for _, l := range greyFrame(t, false) {
		n[l]++
	}
	for l, c := range n {
		if c < Width*Height/100 {
			t.Fatalf("level %d holds %d pixels, want at least 1%%: %v", l, c, n)
		}
	}
}

// bandPatchX are the four patches of the ramp frame's own band (y 256-299).
var bandPatchX = [4]int{54, 130, 206, 282}

// In the ramp frame the bottom band is white and apart from the picture: a 2 px
// black rule at y 256-257, four 64×28 patches (1 px black border, an interior of
// one level each, white to black) at y 261-288, and font8x8 labels at y 290-297;
// nothing else, so no picture pixel in y 256-299; above the band the frame is
// the picture. The first 10 s frame is full bleed.
func TestRampFrameHasItsOwnBand(t *testing.T) {
	pic, ramp := greyFrame(t, false), greyFrame(t, true)
	for y := range 256 {
		for x := range Width {
			if pic[y*Width+x] != ramp[y*Width+x] {
				t.Fatalf("the ramp frame changed (%d,%d), above the band", x, y)
			}
		}
	}
	black := 0
	for x := range Width { // the clean frame reaches the bottom edge: picture in the band rows
		for y := 256; y < Height; y++ {
			if pic[y*Width+x] != 0 {
				black++
			}
		}
	}
	if black < 2000 {
		t.Fatalf("the clean frame has only %d non-white pixels in y 256-299: it must be full bleed", black)
	}
	label := [4]string{"WHITE", "LIGHT", "DARK", "BLACK"}
	expect := make([]uint8, Width*44) // the band as it should be
	for x := range Width {
		expect[x], expect[Width+x] = 3, 3
	}
	for i, px := range bandPatchX {
		for y := 261; y < 289; y++ {
			for x := px; x < px+64; x++ {
				l := uint8(i)
				if x == px || x == px+63 || y == 261 || y == 288 {
					l = 3
				}
				expect[(y-256)*Width+x] = l
			}
		}
		lx := px + (64-8*len(label[i]))/2
		for c, ch := range label[i] {
			bm := glyphRows(t, ch)
			for r := range 8 {
				for b := range 8 {
					if bm[r]>>(7-b)&1 != 0 {
						expect[(290+r-256)*Width+lx+8*c+b] = 3
					}
				}
			}
		}
	}
	for y := 256; y < Height; y++ {
		for x := range Width {
			if got, want := ramp[y*Width+x], expect[(y-256)*Width+x]; got != want {
				t.Fatalf("band pixel (%d,%d) is level %d, want %d", x, y, got, want)
			}
		}
	}
}

// glyphRows is the 8 rows of font8x8's glyph for ch, bit 7 the leftmost pixel.
func glyphRows(t testing.TB, ch rune) []uint8 {
	t.Helper()
	for _, g := range font8x8.Glyphs {
		if g.Rune == ch {
			return g.Bitmaps
		}
	}
	t.Fatalf("font8x8 has no glyph %q", ch)
	return nil
}

func TestGreyFrameAllocatesNothing(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(ScenePicture)
	row := make([]byte, RowBytes)
	if n := testing.AllocsPerRun(20, func() {
		r.SetRamp(false)
		for y := range Height {
			r.GreyRow(0, y, row)
			r.GreyRow(1, y, row)
		}
		r.SetRamp(true)
		for y := range Height {
			r.GreyRow(0, y, row)
			r.GreyRow(1, y, row)
		}
	}); n != 0 {
		t.Fatalf("a four-grey frame and its ramp frame allocate %v times, want 0", n)
	}
}

// The tables are ours, built from the ladder's parameters in the shipped form
// (PANEL-GRAY-6 note, sections 2-3): one 6-byte group each, byte 0 = 0x01, which
// makes the chip read the phase bytes at one frame each; then the phase bytes
// (level in bits 7-6, frames in bits 5-0), and a repeat of 1 (a repeat of 0 ends
// the refresh). VCOM and WW are `01 N 00 00 00 01`, no drive; each grey pair is
// `01 (0x40|D) (N-D) 00 00 01`: D frames of VDH toward black, then GND to N.
// Tables 0x20 to 0x24 are VCOM, WW, BW, WB, BB, all N frames (the lockstep
// rule), the rest of each 42 bytes zero. This is the vector panel's LadderTables
// test pins.
func TestGreyTablesAreTheShippedGroupsFromTheLadderParameters(t *testing.T) {
	tab, err := NewGreyTables(GreyDrive{N: 30, D1: 10, D2: 20, D3: 30})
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
	tab, err := NewGreyTables(GreyDrive{N: 7, D1: 0, D2: 3, D3: 7})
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
// refused; nothing may leak into the level bits of a phase byte.
func TestGreyTablesBounds(t *testing.T) {
	for _, d := range []GreyDrive{{N: 64}, {N: 0}, {N: 30, D1: 31}, {N: 30, D3: -1}, {N: 255, D2: 255}, {N: -5}, {N: 63, D2: 64}} {
		if _, err := NewGreyTables(d); err == nil {
			t.Fatalf("NewGreyTables(%+v) = nil error", d)
		}
	}
	for _, d := range []GreyDrive{{N: 63, D1: 21, D2: 42, D3: 63}, {N: 1, D1: 0, D2: 0, D3: 1}, {N: 40, D1: 13, D2: 26, D3: 40}} {
		tab, err := NewGreyTables(d)
		if err != nil {
			t.Fatalf("NewGreyTables(%+v): %v", d, err)
		}
		for i := range tab {
			if f := int(tab[i][1]&0x3F) + int(tab[i][2]&0x3F); f != d.N || tab[i][5] != 1 || tab[i][1]&0xC0 > 0x40 || tab[i][2]&0xC0 != 0 {
				t.Fatalf("%+v: table %#x % X plays %d frames, want %d with level bits only 00 or 01", d, 0x20+i, tab[i][:6], f, d.N)
			}
		}
	}
}

// The default drive is the ladder's (PANEL-LADDER-3-CAM, measured): N = 24
// frames (163 + 19.8 N = 638 ms), the light grey after 1 frame of drive (0.79
// of white), the dark after 3 (about 0.42, interpolated between 2 and 4), black
// after all 24 (0.03). A Show starts with exactly these five tables.
func TestShowStartsWithTheMeasuredGreyDrive(t *testing.T) {
	if defaultGreyDrive != (GreyDrive{N: 24, D1: 1, D2: 3, D3: 24}) {
		t.Fatalf("default drive %+v, want N 24, D1 1, D2 3, D3 24", defaultGreyDrive)
	}
	g := newGreyShow()
	want := [5][]byte{
		{0x01, 0x18, 0x00, 0x00, 0x00, 0x01}, // 20 VCOM: 24 frames
		{0x01, 0x18, 0x00, 0x00, 0x00, 0x01}, // 21 WW
		{0x01, 0x43, 0x15, 0x00, 0x00, 0x01}, // 22 BW (dark): VDH 3, GND 21
		{0x01, 0x41, 0x17, 0x00, 0x00, 0x01}, // 23 WB (light): VDH 1, GND 23
		{0x01, 0x58, 0x00, 0x00, 0x00, 0x01}, // 24 BB (black): VDH 24
	}
	g.toPicture(t)
	if len(g.tables) != 1 || g.tables[0] != &g.Show.greyTab {
		t.Fatal("the entry refresh was not given the show's tables")
	}
	for i := range want {
		if !bytes.Equal(g.Show.greyTab[i][:6], want[i]) {
			t.Fatalf("table %#x starts % X, want % X", 0x20+i, g.Show.greyTab[i][:6], want[i])
		}
		for j, b := range g.Show.greyTab[i][6:] {
			if b != 0 {
				t.Fatalf("table %#x has byte %#x at %d after the group", 0x20+i, b, 6+j)
			}
		}
	}
}

// What a Show uses until SetGreyDrive changes it is the default above; a drive
// that does not fit is refused.
func TestShowGreyUsesTheConfiguredDrive(t *testing.T) {
	g := newGreyShow()
	if err := g.Show.SetGreyDrive(GreyDrive{N: 6, D1: 2, D2: 4, D3: 6}); err != nil {
		t.Fatal(err)
	}
	g.toPicture(t)
	if len(g.tables) != 1 || g.tables[0] != &g.Show.greyTab || g.Show.greyTab[3][0] != 0x01 || g.Show.greyTab[3][1] != 0x40|2 {
		t.Fatalf("the refresh was given %v, want the show's tables for drive (6, 2, 4, 6)", g.tables)
	}
	if err := g.Show.SetGreyDrive(GreyDrive{N: 64}); err == nil {
		t.Fatal("SetGreyDrive accepted 64 frames")
	}
	if g.Show.greyTab[3][0] != 0x01 || g.Show.greyTab[3][1] != 0x40|2 {
		t.Fatal("a refused drive changed the tables")
	}
}

// greyShow is a fake show with a four-grey refresh that records each call.
type greyShow struct {
	*fakeShow
	greys  []uint32 // the clock at each four-grey refresh, after it
	ramps  []bool   // whether the planes carried the ramp
	tables []*[5][42]byte
	frames [][2][]byte // first row of each plane, to see what was drawn
}

func newGreyShow() *greyShow {
	g := &greyShow{fakeShow: newFakeShow()}
	var row [RowBytes]byte
	g.Show.Grey = func(tables *[5][42]byte, a, b func(y int, dst []byte)) error {
		for y := range Height {
			a(y, row[:])
		}
		for y := range Height {
			b(y, row[:])
		}
		g.greys = append(g.greys, g.t)
		g.ramps = append(g.ramps, g.r.ramp)
		g.tables = append(g.tables, tables)
		return nil
	}
	return g
}

func (g *greyShow) toPicture(t *testing.T) uint32 {
	t.Helper()
	for g.Scene() != ScenePicture && g.t < 100_000 {
		g.run(g.t + 10)
	}
	if g.Scene() != ScenePicture {
		t.Fatal("the Picture never came")
	}
	return g.since
}

// One four-grey refresh on entry, a second with the ramp at 10 s, nothing
// else drawn (no 1-bit refresh, no partial update), gone at 16 s.
func TestShowFourGreyPictureTwoSlowUpdatesAndNoPartial(t *testing.T) {
	g := newGreyShow().withPartialG()
	start := g.toPicture(t)
	if len(g.greys) != 1 || g.ramps[0] {
		t.Fatalf("%d four-grey refreshes on entry, ramp %v; want one, clean", len(g.greys), g.ramps)
	}
	full, p0 := g.refreshes, g.partials
	if g.refreshes != 2 { // Title, Type: the Picture's entry was the grey refresh, not a 1-bit one
		t.Fatalf("%d 1-bit refreshes before the Picture, want 2 (Title, Type)", g.refreshes)
	}
	g.run(start + 9_990)
	if len(g.greys) != 1 {
		t.Fatalf("a second four-grey refresh before 10 s")
	}
	g.run(start + 10_000)
	if len(g.greys) != 2 || !g.ramps[1] {
		t.Fatalf("%d four-grey refreshes at 10 s, ramp %v; want two, the second with the ramp", len(g.greys), g.ramps)
	}
	g.run(start + 15_990)
	if g.Scene() != ScenePicture || len(g.greys) != 2 {
		t.Fatalf("scene %d, %d four-grey refreshes before 16 s", g.Scene(), len(g.greys))
	}
	g.run(start + 16_000)
	if g.Scene() == ScenePicture {
		t.Fatal("the Picture is still up at 16 s")
	}
	if g.refreshes != full+1 || g.partials != p0 {
		t.Fatalf("%d 1-bit refreshes and %d partials during the Picture, want only the next scene's entry and none", g.refreshes-full, g.partials-p0)
	}
	for _, tb := range g.tables {
		if tb != &g.Show.greyTab {
			t.Fatal("the refresh was not given the show's tables")
		}
	}
}

// withPartialG gives the show a Partial that counts calls (the Picture must
// make none).
func (g *greyShow) withPartialG() *greyShow {
	g.fakeShow.withPartial()
	return g
}

// Pausing before 10 s holds the ramp back: the dwell clock is stopped.
func TestShowFourGreyRampWaitsOutAPause(t *testing.T) {
	g := newGreyShow()
	start := g.toPicture(t)
	g.run(start + 4_000)
	g.press(panel.Confirm, 100)
	g.run(g.t + 20_000)
	if len(g.greys) != 1 {
		t.Fatalf("%d four-grey refreshes while paused, want 1", len(g.greys))
	}
	g.press(panel.Confirm, 100)
	g.run(g.t + 5_000)
	if len(g.greys) != 1 {
		t.Fatalf("the ramp came %d ms early after the resume", 1_000)
	}
	g.run(g.t + 2_000)
	if len(g.greys) != 2 || !g.ramps[1] {
		t.Fatalf("%d four-grey refreshes after the rest of the 10 s, want the ramp", len(g.greys))
	}
}

// Without a four-grey refresh the scene is the split dither of before: its
// 1-bit refresh on entry and 12 s, and the existing golden still holds.
func TestPictureFallsBackToTheSplitDitherWithoutAGreyRefresh(t *testing.T) {
	f := newFakeShow()
	for f.Scene() != ScenePicture {
		f.run(f.t + 10)
	}
	start := f.since
	if f.refreshes != 3 {
		t.Fatalf("%d 1-bit refreshes at the Picture, want 3 (Title, Type, Picture)", f.refreshes)
	}
	f.run(start + 11_990)
	if f.Scene() != ScenePicture {
		t.Fatal("the fallback left before 12 s")
	}
	f.run(start + 12_000)
	if f.Scene() == ScenePicture {
		t.Fatal("the fallback is still up at 12 s")
	}
	if !bytes.Equal(renderScene(t, ScenePicture), []byte(pictureBits)) {
		t.Fatal("the fallback no longer renders the split dither")
	}
}

// There is one table builder: NewGreyTables is panel.LadderTables, so the two
// cannot drift (their golden vectors were byte-identical already), and the
// errors of the ladder's builder are this package's ErrGreyDrive.
func TestNewGreyTablesIsTheLadderBuilder(t *testing.T) {
	for _, d := range []GreyDrive{{24, 1, 3, 24}, {30, 10, 20, 30}, {7, 0, 3, 7}, {1, 0, 0, 1}, {63, 21, 42, 63}} {
		got, err := NewGreyTables(d)
		want, werr := panel.LadderTables(d.N, d.D1, d.D2, d.D3)
		if err != nil || werr != nil || got != want {
			t.Fatalf("NewGreyTables(%+v) = %v, LadderTables %v: tables equal %v", d, err, werr, got == want)
		}
	}
	for _, d := range []GreyDrive{{0, 0, 0, 0}, {64, 0, 0, 0}, {30, 31, 0, 0}, {30, -1, 0, 0}} {
		if _, err := NewGreyTables(d); err != ErrGreyDrive {
			t.Fatalf("NewGreyTables(%+v) error %v, want ErrGreyDrive", d, err)
		}
	}
}

// The Picture logs both refreshes of each four-grey call, the white clear and
// the greys, on the entry and on the ramp.
func TestPictureLogsTheGreyTimes(t *testing.T) {
	g := newGreyShow().withPartialG()
	rec := &logRecorder{buf: make([]byte, 0, 1<<20)}
	g.Show.Log = rec.log
	g.Show.GreyTimes = func() (int, int) { return 1100, 638 }
	start := g.toPicture(t)
	g.run(start + 10_000)
	if n := count(rec, "grey clear_ms=1100 grey_ms=638"); n != 2 {
		t.Fatalf("%d grey lines, want 2 (entry and ramp): %q", n, rec.lines())
	}
	if got := string(AppendGrey(nil, 1100, 638)); got != "grey clear_ms=1100 grey_ms=638\n" {
		t.Fatalf("grey line %q", got)
	}
}
