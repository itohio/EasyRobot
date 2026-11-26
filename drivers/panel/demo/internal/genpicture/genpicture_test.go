package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"strings"
	"testing"
)

// load renders the source photograph named by $EARTHRISE_JPG. The 311 KB
// source is not in the tree and there is no default path, so a checkout without
// the variable skips the tests that need it, and says what to set.
func load(t *testing.T) []byte {
	t.Helper()
	path, err := sourcePath("")
	if err != nil {
		t.Skipf("%v", err)
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("source photograph absent (%v): set EARTHRISE_JPG to NASA AS08-14-2383 (SHA-256 %s)", err, sourceSHA)
	}
	if sum := sha256.Sum256(data); hex.EncodeToString(sum[:]) != sourceSHA {
		t.Fatalf("%s is not the recorded photograph: SHA-256 %x, want %s", path, sum, sourceSHA)
	}
	img, err := decode(path)
	if err != nil {
		t.Fatal(err)
	}
	return render(img)
}

func TestRenderIsExactlyOneFrameAndDeterministic(t *testing.T) {
	a, b := load(t), load(t)
	if len(a) != 15000 {
		t.Fatalf("bitmap is %d bytes, want 15000", len(a))
	}
	if !bytes.Equal(a, b) {
		t.Fatal("two runs give different bitmaps")
	}
}

// The committed file is what the generator writes now.
func TestCommittedFileIsTheGeneratorsOutput(t *testing.T) {
	want := source(load(t))
	got, err := os.ReadFile("../../picture_data.go")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatal("picture_data.go differs from the generator's output: run go generate ./drivers/panel/demo")
	}
}

func black(bm []byte, x, y int) bool { return bm[y*50+x/8]&(0x80>>(x%8)) == 0 }

// Both dithers draw the same picture: the Earth straddles the hairline, so
// each half holds ink there, and the halves differ in pixels (two algorithms).
func TestHalvesAreTwoDithersOfOnePicture(t *testing.T) {
	bm := load(t)
	ink := func(x0, x1 int) (n int) {
		for y := 0; y < 300; y++ {
			for x := x0; x < x1; x++ {
				if !black(bm, x, y) {
					n++
				}
			}
		}
		return
	}
	l, r := ink(0, 200), ink(201, 400)
	if l < 4000 || r < 4000 {
		t.Fatalf("white pixels left %d right %d: each half needs a picture", l, r)
	}
	// the Earth: bright pixels in a window across the split, both sides
	for _, w := range [][2]int{{120, 199}, {201, 280}} {
		n := 0
		for y := 60; y < 140; y++ {
			for x := w[0]; x < w[1]; x++ {
				if !black(bm, x, y) {
					n++
				}
			}
		}
		if n < 400 {
			t.Fatalf("only %d white pixels in x %d–%d, y 60–139: the Earth is not across the split", n, w[0], w[1])
		}
	}
}

// loadGrey renders the four-level image from the same source photograph.
func loadGrey(t *testing.T) *greyImage {
	t.Helper()
	path, err := sourcePath("")
	if err != nil {
		t.Skipf("%v", err)
	}
	if _, err := os.Stat(path); err != nil {
		t.Skipf("source photograph absent (%v): see load", err)
	}
	load(t) // checks the source's SHA-256
	img, err := decode(path)
	if err != nil {
		t.Fatal(err)
	}
	return renderGrey(img)
}

// The level-to-pair map is one table of four distinct pair states.
func TestGreyPairTableIsFourDistinctStates(t *testing.T) {
	seen := map[[2]byte]bool{}
	for lvl, p := range greyPair {
		if p[0] > 1 || p[1] > 1 || seen[p] {
			t.Fatalf("level %d: pair %v repeats or is not two bits", lvl, p)
		}
		seen[p] = true
	}
	if len(seen) != 4 {
		t.Fatalf("%d pair states, want 4", len(seen))
	}
}

func TestGreyPlanesAreTwoFifteenThousandBytePlanesAndDeterministic(t *testing.T) {
	a, b := loadGrey(t), loadGrey(t)
	if len(a.plane[0]) != 15000 || len(a.plane[1]) != 15000 {
		t.Fatalf("planes are %d and %d bytes, want 15000 each", len(a.plane[0]), len(a.plane[1]))
	}
	if !bytes.Equal(a.plane[0], b.plane[0]) || !bytes.Equal(a.plane[1], b.plane[1]) {
		t.Fatal("two runs give different planes")
	}
}

func TestGreyCommittedFileIsTheGeneratorsOutput(t *testing.T) {
	want := greySource(loadGrey(t))
	got, err := os.ReadFile("../../picture_grey_data.go")
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatal("picture_grey_data.go differs from the generator's output: run go generate ./drivers/panel/demo")
	}
}

// All four levels are in the picture, none of them a speck, and the planes
// decode to the levels the quantiser chose.
func TestGreyHistogramHasAllFourLevels(t *testing.T) {
	g := loadGrey(t)
	var n [4]int
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			lvl := g.decode(x, y)
			if lvl != g.levels[y*w+x] {
				t.Fatalf("(%d,%d): the planes decode to level %d, the quantiser chose %d", x, y, lvl, g.levels[y*w+x])
			}
			n[lvl]++
		}
	}
	for lvl, c := range n {
		if c < w*h/100 {
			t.Fatalf("level %d holds %d of %d pixels, want at least 1%%: histogram %v", lvl, c, w*h, n)
		}
	}
}

// The ramp frame has its own white band, y 256-299, full width, apart from the
// picture: a 2 px black rule at y 256-257, then four 64×28 patches (a 1 px black
// border, an interior in one level each, white to black) at x 54, 130, 206 and
// 282, y 261-288, 12 px apart, with font8x8 labels under them at y 290-297. The
// strip is the band, full width, as two planes.
func TestGreyRampBandAndStrip(t *testing.T) {
	g := loadGrey(t)
	if stripY0 != 256 || stripRows != 44 || stripBytes != 50 {
		t.Fatalf("strip is y %d, %d rows, %d bytes a row; want y 256, 44 rows, 50 bytes", stripY0, stripRows, stripBytes)
	}
	if len(g.stripPlane[0]) != 44*50 || len(g.stripPlane[1]) != 44*50 {
		t.Fatalf("strip planes %d and %d bytes, want %d", len(g.stripPlane[0]), len(g.stripPlane[1]), 44*50)
	}
	patchX := []int{54, 130, 206, 282}
	inPatch := func(x, y int) bool {
		for _, px := range patchX {
			if x >= px && x < px+64 && y >= 261 && y < 289 {
				return true
			}
		}
		return false
	}
	inLabel := func(x, y int) bool {
		if y < 290 || y > 297 {
			return false
		}
		for _, px := range patchX {
			if x >= px && x < px+64 {
				return true
			}
		}
		return false
	}
	for x := 0; x < w; x++ {
		for _, y := range []int{256, 257} {
			if g.rampDecode(x, y) != 3 {
				t.Fatalf("the rule at (%d,%d) is level %d, want black", x, y, g.rampDecode(x, y))
			}
		}
	}
	for y := 256; y < h; y++ {
		for x := 0; x < w; x++ {
			if y < 258 || inPatch(x, y) || inLabel(x, y) {
				continue
			}
			if got := g.rampDecode(x, y); got != 0 {
				t.Fatalf("(%d,%d) in the band is level %d, want white: no picture in the band", x, y, got)
			}
		}
	}
	for i, px := range patchX {
		for y := 261; y < 289; y++ {
			for x := px; x < px+64; x++ {
				want := uint8(i)
				if x == px || x == px+63 || y == 261 || y == 288 {
					want = 3 // the 1 px border
				}
				if got := g.rampDecode(x, y); got != want {
					t.Fatalf("patch %d (%d,%d) is level %d, want %d", i, x, y, got, want)
				}
			}
		}
		ink := 0
		for y := 290; y < 298; y++ {
			for x := px; x < px+64; x++ {
				if g.rampDecode(x, y) == 3 {
					ink++
				}
			}
		}
		if ink < 15 {
			t.Fatalf("label %d holds %d ink pixels", i, ink)
		}
	}
	// the picture above the band is the picture without the ramp
	for y := 0; y < 256; y++ {
		for x := 0; x < w; x++ {
			if g.rampDecode(x, y) != g.decode(x, y) {
				t.Fatalf("the ramp image differs from the picture at (%d,%d), above the band", x, y)
			}
		}
	}
}

// The source photograph has no default path: -src names it, or $EARTHRISE_JPG
// does, and with neither the generator says what to set instead of guessing.
func TestSourceHasNoDefaultPath(t *testing.T) {
	t.Setenv("EARTHRISE_JPG", "")
	if p, err := sourcePath(""); err == nil || p != "" || !strings.Contains(err.Error(), "EARTHRISE_JPG") {
		t.Fatalf("sourcePath with neither = %q, %v; want an error that names EARTHRISE_JPG", p, err)
	}
	t.Setenv("EARTHRISE_JPG", "/env/earthrise.jpg")
	if p, err := sourcePath(""); err != nil || p != "/env/earthrise.jpg" {
		t.Fatalf("sourcePath from the environment = %q, %v", p, err)
	}
	if p, err := sourcePath("/flag/earthrise.jpg"); err != nil || p != "/flag/earthrise.jpg" {
		t.Fatalf("the flag must win over the environment: %q, %v", p, err)
	}
}
