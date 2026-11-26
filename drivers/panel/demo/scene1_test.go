package demo

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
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
		{32, 108, 367, 155},  // abugaga, 7 glyphs × 48 px, centred on x 200
		{104, 180, 295, 195}, // e-paper demo, 12 glyphs × 16 px
		{100, 200, 299, 207}, // build id and 400×300 · 1 bit, 25 glyphs × 8 px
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
	for i, name := range map[int]string{6: "abugaga", 7: "e-paper demo", 8: "build id line"} {
		if ink[i] < 100 {
			t.Fatalf("%s box holds %d black pixels, want text", name, ink[i])
		}
	}
	// The title band holds the scene name at the left, x 8–87, y 4–19.
	titleInk := 0
	for y := 4; y <= 19; y++ {
		for x := 8; x < 88; x++ {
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

// The wordmark is centred on x 200: its ink is symmetric to within a glyph's
// side bearing.
func TestScene1WordmarkIsCentred(t *testing.T) {
	buf := render(t)
	left, right := Width, -1
	for y := 108; y <= 155; y++ {
		for x := range Width {
			if isBlack(buf, x, y) {
				left, right = min(left, x), max(right, x)
			}
		}
	}
	if mid := (left + right) / 2; mid < 192 || mid > 208 {
		t.Fatalf("the wordmark spans x %d–%d, its middle %d is not near 200", left, right, mid)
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
	y := 0
	if n := testing.AllocsPerRun(600, func() {
		r.Row(y%Height, row[:])
		y++
	}); n != 0 {
		t.Fatalf("Row allocates %v times per call, want 0", n)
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
