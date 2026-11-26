package demo

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

// renderScene draws one scene through Row, rows in order.
func renderScene(t testing.TB, scene int) []byte {
	t.Helper()
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(scene)
	buf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.Row(y, buf[y*RowBytes:(y+1)*RowBytes])
	}
	return buf
}

// inkBox is the black pixels' bounding box in rows y0–y1 and columns x0–x1;
// n is how many there are.
func inkBox(buf []byte, x0, y0, x1, y1 int) (box rect, n int) {
	box = rect{Width, Height, -1, -1}
	for y := y0; y <= y1; y++ {
		for x := x0; x <= x1; x++ {
			if isBlack(buf, x, y) {
				n++
				box = rect{min(box.x0, x), min(box.y0, y), max(box.x1, x), max(box.y1, y)}
			}
		}
	}
	return box, n
}

func TestScene2TypeSpecimens(t *testing.T) {
	buf := renderScene(t, SceneType)
	// Rows of the four specimens (cap top at ux's y 44, 96, 134, 166) and the
	// gaps between them: the gaps hold no ink, so no line touches the next.
	lines := []struct {
		name   string
		y0, y1 int
	}{
		{"32 px", 44, 89}, {"16 px", 96, 121}, {"10 px", 134, 153}, {"5 px", 164, 174},
	}
	for _, l := range lines {
		box, n := inkBox(buf, 0, l.y0, Width-1, l.y1)
		if n < 100 {
			t.Fatalf("%s line holds %d black pixels, want text", l.name, n)
		}
		if box.x0 < 16 || box.x1 > 384 {
			t.Fatalf("%s line's ink spans x %d–%d, want inside x 16–384", l.name, box.x0, box.x1)
		}
	}
	for _, gap := range [][2]int{{29, 43}, {90, 95}, {122, 133}, {154, 163}, {175, 185}, {187, 192}} {
		if box, n := inkBox(buf, 0, gap[0], Width-1, gap[1]); n != 0 {
			t.Fatalf("rows %d–%d should be white between lines, ink at x %d–%d y %d–%d (%d px)", gap[0], gap[1], box.x0, box.x1, box.y0, box.y1, n)
		}
	}
	// The 32 px line is cut at a word boundary ("Sphinx of black"), the 16 px
	// line at "judge": their ink ends before the size label (x 354–384).
	if box, _ := inkBox(buf, 0, 44, 340, 89); box.x1 > 340 {
		t.Fatalf("32 px text reaches x %d", box.x1)
	}
	if box, _ := inkBox(buf, 0, 96, 340, 121); box.x1 > 340 {
		t.Fatalf("16 px text reaches x %d", box.x1)
	}
	// Each size label sits at the right margin, inside x 384.
	for _, l := range lines {
		box, n := inkBox(buf, 350, l.y0, Width-1, l.y1)
		if n == 0 || box.x1 > 384 || box.x1 < 376 {
			t.Fatalf("%s label: %d black pixels, last ink x %d, want a label ending by x 384", l.name, n, box.x1)
		}
	}
	// The cap line of the 32 px text is where ux put it, y 44, and its
	// baseline 34 px below.
	if box, _ := inkBox(buf, 16, 40, 60, 80); box.y0 != 44 {
		t.Fatalf("the 32 px S starts at y %d, want 44", box.y0)
	}
}

func TestScene2RuleParagraphAndFurniture(t *testing.T) {
	buf := renderScene(t, SceneType)
	for x := 16; x < 384; x++ {
		if !isBlack(buf, x, 186) {
			t.Fatalf("the 1 px rule is white at (%d,186)", x)
		}
	}
	for _, p := range [][2]int{{16, 185}, {200, 185}, {383, 187}, {200, 187}, {15, 186}, {384, 186}} {
		if isBlack(buf, p[0], p[1]) {
			t.Fatalf("(%d,%d) is black beside the 1 px rule (x 16–383, y 186)", p[0], p[1])
		}
	}
	// The paragraph: three lines of 5 px type in x 16–384 below the rule.
	for i := range 3 {
		base := paraBase + paraLineDy*i
		box, n := inkBox(buf, 0, base-4, Width-1, base)
		if n < 100 || box.x0 < 16 || box.x1 > 384 {
			t.Fatalf("paragraph line %d: %d black pixels, ink x %d–%d, want text inside x 16–384", i+1, n, box.x0, box.x1)
		}
	}
	if box, n := inkBox(buf, 0, 217, Width-1, 285); n != 0 {
		t.Fatalf("ink below the paragraph at x %d–%d y %d–%d", box.x0, box.x1, box.y0, box.y1)
	}
	// Scene 2 has no frame and nothing outside x 16–384 in the content area.
	if box, n := inkBox(buf, 0, 29, 15, 285); n != 0 {
		t.Fatalf("ink left of x 16 in the content area: x %d–%d y %d–%d", box.x0, box.x1, box.y0, box.y1)
	}
	if box, n := inkBox(buf, 385, 29, Width-1, 285); n != 0 {
		t.Fatalf("ink right of x 384 in the content area: x %d–%d y %d–%d", box.x0, box.x1, box.y0, box.y1)
	}
	// Title band: the rule and the scene's name; footer: tick 2 filled.
	for _, y := range []int{26, 27} {
		for x := range Width {
			if !isBlack(buf, x, y) {
				t.Fatalf("title rule white at (%d,%d)", x, y)
			}
		}
	}
	if box, n := inkBox(buf, 0, 0, Width-1, 24); n < 80 || box.x1 > 70 || box.x0 < 8 {
		t.Fatalf("title band holds %d black pixels at x %d–%d, want the word Type at the left", n, box.x0, box.x1)
	}
	for i := range 6 {
		x0 := 8 + 14*i
		for y := 288; y <= 293; y++ {
			for x := x0; x < x0+10; x++ {
				edge := x == x0 || x == x0+9 || y == 288 || y == 293
				if want := i == 1 || edge; isBlack(buf, x, y) != want {
					t.Fatalf("tick %d pixel (%d,%d) black=%v, want %v (tick 2 filled, the others outlined)", i+1, x, y, !want, want)
				}
			}
		}
	}
}

func TestScenesDiffer(t *testing.T) {
	a, b := renderScene(t, SceneTitle), renderScene(t, SceneType)
	same := true
	for i := range a {
		if a[i] != b[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatalf("scene 1 and scene 2 render the same frame")
	}
	if got := render(t); string(got) != string(a) {
		t.Fatalf("scene 1 changed: the default scene no longer renders as before")
	}
}

// TestWriteScene2PNG writes scene 2 when DEMO_PNG_DIR names a folder:
// frame-2.png (400×300) and frame-2-2x.png (800×600, nearest neighbour).
func TestWriteScene2PNG(t *testing.T) {
	dir := os.Getenv("DEMO_PNG_DIR")
	if dir == "" {
		t.Skip("DEMO_PNG_DIR not set")
	}
	buf := renderScene(t, SceneType)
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
		name := "frame-2.png"
		if scale == 2 {
			name = "frame-2-2x.png"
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
