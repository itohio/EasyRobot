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
func renderScene(t testing.TB, scene int) []byte { return renderView(t, View{Scene: scene}) }

// renderView draws one view through Row, rows in order.
func renderView(t testing.TB, v View) []byte {
	t.Helper()
	var r Renderer
	r.Init(testBuildID)
	r.SetView(v)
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
		{"32 px", 44, 89}, {"16 px", 96, 121}, {"10 px", 134, 153}, {"5 px", 163, 174},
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
	for _, gap := range [][2]int{{29, 43}, {90, 95}, {122, 133}, {154, 162}, {175, 185}, {187, 192}} {
		if box, n := inkBox(buf, 0, gap[0], Width-1, gap[1]); n != 0 {
			t.Fatalf("rows %d–%d should be white between lines, ink at x %d–%d y %d–%d (%d px)", gap[0], gap[1], box.x0, box.x1, box.y0, box.y1, n)
		}
	}
	// Each size label sits at the right margin, inside x 384.
	for _, l := range lines {
		box, n := inkBox(buf, 350, l.y0, Width-1, l.y1)
		if n == 0 || box.x1 > 384 || box.x1 < 376 {
			t.Fatalf("%s label: %d black pixels, last ink x %d, want a label ending by x 384", l.name, n, box.x1)
		}
	}
	// The 32 px line's tallest ink starts at ux's y 44 (within 1 px: the round
	// letters overshoot the cap line).
	if box, _ := inkBox(buf, 16, 40, 340, 80); box.y0 < 44 || box.y0 > 45 {
		t.Fatalf("the 32 px line's ink starts at y %d, want 44–45", box.y0)
	}
}

// The words of scene 2: ux's decision is whole phrases, no cuts. The 32 px
// line is "Judge my vow", the 16 px line "Sphinx of black quartz", and the 10 px
// and 5 px lines keep the whole pangram. No line ends on a cut word, a comma
// or an ellipsis, and each line's ink ends before its size label.
// verify's 1 px: each line's cap tops land on ux's y (44, 96, 134, 166). The
// faces' H sits one row below the top of the glyph box, so the baseline is set
// from the H's YOffset (capRise), not from its height.
func TestScene2CapTopsLandOnUxY(t *testing.T) {
	buf := renderScene(t, SceneType)
	for i, top := range []int{44, 96, 134, 166} {
		rows := [][2]int{{40, 92}, {92, 124}, {128, 156}, {160, 178}}[i]
		// The text only: the labels are in the Small face and sit right of x 340.
		if box, _ := inkBox(buf, 16, rows[0], 340, rows[1]); box.y0 != top {
			t.Fatalf("line %d: the tallest ink starts at y %d, want the cap top at y %d", i+1, box.y0, top)
		}
	}
}

func TestScene2LinesAreWholePhrases(t *testing.T) {
	const pangram = "Sphinx of black quartz, judge my vow"
	want := []struct{ text, label string }{
		{"Judge my vow", "32 px"},
		{"Sphinx of black quartz", "16 px"},
		{pangram, "10 px"},
		{pangram, "5 px"},
	}
	if len(specimens) != len(want) {
		t.Fatalf("%d specimens, want %d", len(specimens), len(want))
	}
	buf := renderScene(t, SceneType)
	rows := [][2]int{{44, 89}, {96, 121}, {134, 153}, {164, 174}}
	for i, w := range want {
		sp := specimens[i]
		if sp.text != w.text || sp.label != w.label {
			t.Fatalf("line %d reads %q labelled %q, want %q labelled %q", i+1, sp.text, sp.label, w.text, w.label)
		}
		if last := sp.text[len(sp.text)-1]; last == ',' || last == '.' || last == ' ' {
			t.Fatalf("line %d %q ends on %q, want a whole word", i+1, sp.text, last)
		}
		// The label's ink starts at labelLeft; the text's advance plus a
		// margin of 8 px must end before it, and the 7 columns before the
		// label are blank in the rendered line.
		left, _ := Small.Ink(sp.label)
		labelLeft := typeRight - int(Small.Advance(sp.label)) + int(left)
		if end := typeX + int(sp.face.Advance(sp.text)); end > labelLeft-8 {
			t.Fatalf("line %d %q ends at x %d, its label starts at x %d: need 8 px between", i+1, sp.text, end, labelLeft)
		}
		if box, n := inkBox(buf, labelLeft-7, rows[i][0], labelLeft-1, rows[i][1]); n != 0 {
			t.Fatalf("line %d: ink at x %d–%d just before its label (x %d)", i+1, box.x0, box.x1, labelLeft)
		}
		if _, n := inkBox(buf, labelLeft, rows[i][0], typeRight, rows[i][1]); n == 0 {
			t.Fatalf("line %d: no label ink from x %d", i+1, labelLeft)
		}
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

// sceneTick maps every scene to ux's run number minus 1 (Title 1, Type 2,
// Picture 3, Widgets 4, Life 5, Boids 6). The Picture has no footer today, but
// an unset entry would read as 0, Title's tick, the day it gets one.
func TestSceneTickHasAnEntryForEveryScene(t *testing.T) {
	want := map[int]int{SceneTitle: 0, SceneType: 1, ScenePicture: 2, SceneWidgets: 3, SceneLife: 4, SceneBoids: 5}
	if len(want) != Scenes {
		t.Fatalf("%d scenes, the test knows %d", Scenes, len(want))
	}
	seen := map[int]int{}
	for scene, tick := range want {
		if sceneTick[scene] != tick {
			t.Fatalf("sceneTick[%d] = %d, want %d (ux's run number %d)", scene, sceneTick[scene], tick, tick+1)
		}
		if other, dup := seen[sceneTick[scene]]; dup {
			t.Fatalf("scenes %d and %d share footer tick %d", other, scene, sceneTick[scene])
		}
		seen[sceneTick[scene]] = scene
	}
	if sceneTick[ScenePicture] == sceneTick[SceneTitle] {
		t.Fatalf("the Picture would show Title's tick")
	}
}
