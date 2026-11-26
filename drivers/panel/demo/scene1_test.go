package demo

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"tinygo.org/x/tinyfont/freesans"
)

const testBuildID = "test123"

// render draws the frame through Row, in the order the panel driver asks.
func render(t testing.TB) []byte {
	t.Helper()
	var r Renderer
	r.Init(testBuildID)
	buf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.Row(y, buf[y*RowBytes:(y+1)*RowBytes])
	}
	return buf
}

// isBlack reports whether the packed frame has ink at (x, y): bit 7 is the
// leftmost pixel and bit 1 is white.
func isBlack(buf []byte, x, y int) bool {
	return buf[y*RowBytes+x/8]&(0x80>>(x%8)) == 0
}

type rect struct{ x0, y0, x1, y1 int } // inclusive

func (r rect) has(x, y int) bool { return x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1 }

func TestScene1FrameHasTheFurniture(t *testing.T) {
	buf := render(t)
	if len(buf) != 15000 {
		t.Fatalf("frame is %d bytes, want 15000", len(buf))
	}
	for _, y := range []int{26, 27} {
		for x := range Width {
			if !isBlack(buf, x, y) {
				t.Fatalf("the rule is white at (%d,%d), want black across y 26–27", x, y)
			}
		}
	}
	for _, p := range [][2]int{{0, 25}, {200, 25}, {399, 25}, {0, 28}, {200, 28}, {399, 28}} {
		if isBlack(buf, p[0], p[1]) {
			t.Fatalf("(%d,%d) is black beside the rule, which is 2 px (y 26–27)", p[0], p[1])
		}
	}
	// Footer ticks: 10×6 at x 8 + 14·i, y 288–293; tick 1 filled, 2–6 outlined.
	for i := range 6 {
		x0 := 8 + 14*i
		for y := 288; y <= 293; y++ {
			for x := x0; x < x0+10; x++ {
				edge := x == x0 || x == x0+9 || y == 288 || y == 293
				if want := i == 0 || edge; isBlack(buf, x, y) != want {
					t.Fatalf("tick %d pixel (%d,%d) black=%v, want %v (tick 1 filled, the others outlined)", i+1, x, y, !want, want)
				}
			}
		}
	}
	// The frame: 2 px, x 4–395, y 32–282.
	for _, p := range [][2]int{{4, 32}, {395, 32}, {4, 282}, {395, 282}, {5, 33}, {394, 281}, {200, 32}, {200, 33}, {200, 282}, {200, 281}, {4, 150}, {5, 150}, {395, 150}, {394, 150}} {
		if !isBlack(buf, p[0], p[1]) {
			t.Fatalf("frame pixel (%d,%d) is white, want black", p[0], p[1])
		}
	}
	for _, p := range [][2]int{{6, 34}, {393, 34}, {6, 280}, {393, 280}, {3, 150}, {396, 150}, {200, 31}, {200, 283}} {
		if isBlack(buf, p[0], p[1]) {
			t.Fatalf("pixel (%d,%d) beside the frame is black, want white (the frame is 2 px)", p[0], p[1])
		}
	}
}

func TestScene1DrawsNothingOutsideItsBoxes(t *testing.T) {
	buf := render(t)
	allowed := []rect{
		{0, 0, 399, 27},      // title band and rule
		{0, 286, 399, 299},   // footer
		{4, 32, 395, 33},     // frame, top
		{4, 281, 395, 282},   // frame, bottom
		{4, 32, 5, 282},      // frame, left
		{394, 32, 395, 282},  // frame, right
		{37, 100, 362, 167},  // EasyRobot: FreeSans Regular 18 pt at ×2, ink box
		{129, 179, 271, 200}, // e-paper demo: FreeSans Regular 12 pt
		{101, 203, 297, 209}, // build id and 400×300 · 1 bit: font8x8
	}
	ink := make([]int, len(allowed))
	for y := range Height {
		for x := range Width {
			if !isBlack(buf, x, y) {
				continue
			}
			in := false
			for i, r := range allowed {
				if r.has(x, y) {
					in = true
					ink[i]++
				}
			}
			if !in {
				t.Fatalf("(%d,%d) is black, outside the bands, the frame and the text boxes", x, y)
			}
		}
	}
	for i, name := range map[int]string{6: "EasyRobot", 7: "e-paper demo", 8: "build id line"} {
		if ink[i] < 100 {
			t.Fatalf("%s box holds %d black pixels, want text", name, ink[i])
		}
	}
	// The title band holds the scene name at the left, x 8–60, y 0–24.
	titleInk := 0
	for y := 0; y <= 24; y++ {
		for x := 8; x < 60; x++ {
			if isBlack(buf, x, y) {
				titleInk++
			}
		}
	}
	if titleInk < 50 {
		t.Fatalf("the title band's name box holds %d black pixels, want the word Title", titleInk)
	}
	// The footer word ends at x 392 (its last glyph's ink is a few pixels short of it).
	right := -1
	for y := 288; y <= 295; y++ {
		for x := 150; x < Width; x++ {
			if isBlack(buf, x, y) && x > right {
				right = x
			}
		}
	}
	if right < 382 || right > 392 {
		t.Fatalf("the footer word's last ink is at x %d, want it to end at x 392 (382–392)", right)
	}
}

// The wordmark's ink box is centred on x 200 within 2 px, inside x 6–393, and
// 68 px tall: FreeSans Regular 18 pt at ×2 has its ascenders 50 px above the
// baseline (y 150, so the top row is 100) and the y's descender 18 px below it
// (the last row is 167). The ink is 326 px wide.
func TestScene1WordmarkIsCentredAndTall(t *testing.T) {
	buf := render(t)
	left, right, top, bottom := Width, -1, Height, -1
	for y := 40; y <= 175; y++ { // above the subtitle, inside the frame
		for x := 6; x <= 393; x++ {
			if isBlack(buf, x, y) {
				left, right, top, bottom = min(left, x), max(right, x), min(top, y), max(bottom, y)
			}
		}
	}
	if left < 6 || right > 393 {
		t.Fatalf("the wordmark's ink spans x %d–%d, want inside x 6–393", left, right)
	}
	if mid := float64(left+right) / 2; mid < 198 || mid > 202 {
		t.Fatalf("the wordmark's ink spans x %d–%d, its middle %.1f is not within 2 px of 200", left, right, mid)
	}
	if w := right - left + 1; w != 326 {
		t.Fatalf("the wordmark's ink is %d px wide, want 326", w)
	}
	if top != 100 || bottom != 167 || bottom-top+1 != 68 {
		t.Fatalf("the wordmark's ink spans y %d–%d (%d px), want y 100–167 (68 px)", top, bottom, bottom-top+1)
	}
}

// The demo is EasyRobot's: the wordmark reads EasyRobot, and no source of the
// demo, its firmware or the README names the old word.
func TestDemoIsEasyRobots(t *testing.T) {
	if wordmark != "EasyRobot" {
		t.Fatalf("wordmark is %q, want %q", wordmark, "EasyRobot")
	}
	old := "abu" + "gaga" // split so this file does not hold the word itself
	for _, pat := range []string{"*.go", "../cmd/demo/*.go", "../README.md"} {
		files, err := filepath.Glob(pat)
		if err != nil || len(files) == 0 {
			t.Fatalf("no files match %s (%v)", pat, err)
		}
		for _, f := range files {
			src, err := os.ReadFile(f)
			if err != nil {
				t.Fatal(err)
			}
			if bytes.Contains(bytes.ToLower(src), []byte(old)) {
				t.Fatalf("%s names %q", f, old)
			}
		}
	}
	// Every string the scenes draw, in one place.
	for _, s := range []string{wordmark, subtitle, footerWord, spec, "Title", "Type"} {
		if strings.Contains(strings.ToLower(s), old) {
			t.Fatalf("drawn string %q names %q", s, old)
		}
	}
}

// The faces: the wordmark is FreeSans Regular 18 pt at ×2 (cap height 26×2 =
// 52), and every small line (footer, size labels, id line) is font8x8, 8 px
// to the glyph.
func TestFacesAreAsMapped(t *testing.T) {
	if Wordmark.Font != &freesans.Regular18pt7b || Wordmark.Scale != 2 || Wordmark.capHeight() != 52 {
		t.Fatalf("wordmark face is %p ×%d cap %d, want FreeSans Regular 18 pt ×2 cap 52", Wordmark.Font, Wordmark.Scale, Wordmark.capHeight())
	}
	if Small.Font != &font8x8 || Small.Scale != 1 {
		t.Fatalf("small lines are not font8x8 at ×1")
	}
	if w := Small.advance(footerWord); w != 240 {
		t.Fatalf("the footer word is %d px wide in the small face, want 240 (30 glyphs of 8)", w)
	}
	for _, r := range "·×" { // the glyphs the footer and id line need
		if Small.Font.GetGlyph(r).Info().Rune != r {
			t.Fatalf("font8x8 lacks %q", r)
		}
	}
}

// The panel driver asks for rows in order, but the renderer must not depend
// on it: any order gives the same frame.
func TestRowIsIndependentOfOrder(t *testing.T) {
	want := render(t)
	var r Renderer
	r.Init(testBuildID)
	got := make([]byte, len(want))
	for _, y := range []int{299, 0, 150, 29, 30, 31, 270, 120, 1} {
		r.Row(y, got[y*RowBytes:(y+1)*RowBytes])
	}
	for y := range Height {
		r.Row(y, got[y*RowBytes:(y+1)*RowBytes])
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("a frame drawn after out-of-order rows differs from the in-order frame")
	}
}

func TestRowAllocatesNothing(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	var row [RowBytes]byte
	for _, scene := range []int{SceneTitle, SceneType} {
		r.SetScene(scene)
		// One run is a whole frame (300 rows, ten bands), so one allocation
		// anywhere in it shows as a count above 0 (AllocsPerRun rounds the
		// average down).
		if n := testing.AllocsPerRun(3, func() {
			r.SetScene(scene)
			for y := range Height {
				r.Row(y, row[:])
			}
		}); n != 0 {
			t.Fatalf("scene %d: drawing a frame allocates %v times, want 0", scene+1, n)
		}
	}
}

// TestWritePNG writes the rendered frame when DEMO_PNG_DIR names a folder:
// frame.png at 400×300 and frame-2x.png at 800×600, nearest-neighbour.
func TestWritePNG(t *testing.T) {
	dir := os.Getenv("DEMO_PNG_DIR")
	if dir == "" {
		t.Skip("DEMO_PNG_DIR not set")
	}
	buf := render(t)
	for _, scale := range []int{1, 2} {
		img := image.NewGray(image.Rect(0, 0, Width*scale, Height*scale))
		for y := range Height * scale {
			for x := range Width * scale {
				v := uint8(255)
				if isBlack(buf, x/scale, y/scale) {
					v = 0
				}
				img.SetGray(x, y, color.Gray{Y: v})
			}
		}
		name := "frame.png"
		if scale == 2 {
			name = "frame-2x.png"
		}
		f, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := png.Encode(f, img); err != nil {
			t.Fatal(err)
		}
		f.Close()
	}
}
