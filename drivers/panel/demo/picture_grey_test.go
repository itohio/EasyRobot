package demo

import (
	"bytes"
	"errors"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/ladder"
)

// greyLevelOf is the level of the pair (oldBit, newBit): the inverse of the
// one table uc8179.GreyPair.
func greyLevelOf(o, n byte) int {
	for lvl, p := range uc8179.GreyPair {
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

// A Show starts with the device's default drive, whose five tables the device
// pins: the entry refresh is given the show's own copy of them.
func TestShowStartsWithTheDevicesDefaultGreyDrive(t *testing.T) {
	g := newGreyShow()
	g.toPicture(t)
	want, err := uc8179.GreyTables(uc8179.DefaultGreyDrive)
	if err != nil {
		t.Fatal(err)
	}
	if len(g.tables) != 1 || g.tables[0] != &g.Show.greyTab || g.Show.greyTab != want {
		t.Fatal("the entry refresh was not given the show's tables, built from the default drive")
	}
}

// What a Show uses until SetGreyDrive changes it is the default; a drive that
// does not fit is refused.
func TestShowGreyUsesTheConfiguredDrive(t *testing.T) {
	g := newGreyShow()
	if err := g.Show.SetGreyDrive(uc8179.GreyDrive{N: 6, D1: 2, D2: 4, D3: 6}); err != nil {
		t.Fatal(err)
	}
	g.toPicture(t)
	if len(g.tables) != 1 || g.tables[0] != &g.Show.greyTab || g.Show.greyTab[3][0] != 0x01 || g.Show.greyTab[3][1] != 0x40|2 {
		t.Fatalf("the refresh was given %v, want the show's tables for drive (6, 2, 4, 6)", g.tables)
	}
	if err := g.Show.SetGreyDrive(uc8179.GreyDrive{N: 64}); err == nil {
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

// There is one table builder: the ladder's LadderTables is the device's
// GreyTables, so the two cannot drift, and an out-of-range drive is the
// device's ErrGreyDrive from either.
func TestLadderTablesAreTheDevicesBuilder(t *testing.T) {
	for _, d := range []uc8179.GreyDrive{{N: 24, D1: 1, D2: 3, D3: 24}, {N: 30, D1: 10, D2: 20, D3: 30}, {N: 7, D1: 0, D2: 3, D3: 7}, {N: 1}, {N: 63, D1: 21, D2: 42, D3: 63}} {
		got, err := uc8179.GreyTables(d)
		want, werr := ladder.LadderTables(d.N, d.D1, d.D2, d.D3)
		if err != nil || werr != nil || got != want {
			t.Fatalf("GreyTables(%+v) = %v, LadderTables %v: tables equal %v", d, err, werr, got == want)
		}
	}
	for _, d := range []uc8179.GreyDrive{{}, {N: 64}, {N: 30, D1: 31}, {N: 30, D1: -1}} {
		if _, err := ladder.LadderTables(d.N, d.D1, d.D2, d.D3); !errors.Is(err, uc8179.ErrGreyDrive) {
			t.Fatalf("LadderTables for %+v: error %v, want the device's ErrGreyDrive", d, err)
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
