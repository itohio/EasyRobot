package main

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// The blue-noise mask is a permutation of 0 to 4095, the same every time, and
// blue: the pixels of its low thresholds keep their distance on the torus.
func TestBlueMaskIsAPermutationTheSameEveryTimeAndSpreadOut(t *testing.T) {
	m := blueMask()
	var seen [maskN]bool
	for _, r := range m {
		if int(r) >= maskN || seen[r] {
			t.Fatalf("rank %d is out of range or twice", r)
		}
		seen[r] = true
	}
	maskCache = nil
	again := blueMask()
	if *again != *m {
		t.Fatal("two builds of the mask differ")
	}
	// White noise puts 410 points of a 64x64 torus within distance 1 of another
	// one almost always; the 10 % set of the mask keeps them 2 apart at least.
	min2 := func(k int) int {
		var pts [][2]int
		for p, r := range m {
			if int(r) < k {
				pts = append(pts, [2]int{p % maskSize, p / maskSize})
			}
		}
		best := 1 << 30
		for i := range pts {
			for j := i + 1; j < len(pts); j++ {
				dx := min(abs(int32(pts[i][0]-pts[j][0])), maskSize-abs(int32(pts[i][0]-pts[j][0])))
				dy := min(abs(int32(pts[i][1]-pts[j][1])), maskSize-abs(int32(pts[i][1]-pts[j][1])))
				best = min(best, int(dx*dx+dy*dy))
			}
		}
		return best
	}
	if d := min2(maskN / 10); d < 4 {
		t.Fatalf("the lowest tenth of the ranks has two pixels at squared distance %d, want 4 or more", d)
	}
	if d := min2(maskN / 20); d < 8 {
		t.Fatalf("the lowest twentieth has two pixels at squared distance %d, want 8 or more", d)
	}
}

// flat is a picture of one value everywhere.
func flat(v int32) *[w * h]int32 {
	var g [w * h]int32
	for i := range g {
		g[i] = v
	}
	return &g
}

func counts(lv *[w * h]uint8, x0, y0 int) (c [4]int) {
	for y := y0; y < y0+maskSize; y++ {
		for x := x0; x < x0+maskSize; x++ {
			c[lv[y*w+x]]++
		}
	}
	return c
}

// A flat patch between two levels is dithered to exactly the share of dark that
// puts its mean on the picture's: the mask is a permutation, so over a tile the
// count is fixed whatever the mask. Targets 240/160/80/0 (gamma 1), a tile
// aligned to the mask.
func TestBlueDitherOfAFlatPatchHasExactlyTheRightShareOfEachLevel(t *testing.T) {
	values := [4]int32{240, 160, 80, 0}
	for _, c := range []struct {
		v    int32
		want [4]int
	}{
		{240, [4]int{4096, 0, 0, 0}},
		{200, [4]int{2048, 2048, 0, 0}}, // halfway from 240 to 160
		{220, [4]int{3072, 1024, 0, 0}}, // a quarter of the way
		{120, [4]int{0, 2048, 2048, 0}},
		{40, [4]int{0, 0, 2048, 2048}},
		{0, [4]int{0, 0, 0, 4096}},
	} {
		lv := quantiseBlue(flat(c.v), values, 1, blueMask())
		if got := counts(&lv, 0, 0); got != c.want {
			t.Fatalf("flat %d: levels %v, want %v", c.v, got, c.want)
		}
		if got := counts(&lv, maskSize, maskSize); got != c.want {
			t.Fatalf("flat %d, second tile: levels %v, want %v", c.v, got, c.want)
		}
	}
}

// With a display gamma the dither is in linear light: a flat patch's mean light
// (the levels' light by their count) is the picture's, within two grey values.
func TestBlueDitherIsGammaAware(t *testing.T) {
	values := [4]int32{255, 180, 89, 0}
	for _, v := range []int32{200, 128, 70, 30} {
		lv := quantiseBlue(flat(v), values, 2.2, blueMask())
		c := counts(&lv, 0, 0)
		sum := 0.0
		for l, n := range c {
			sum += 255 * math.Pow(float64(values[l])/255, 2.2) * float64(n)
		}
		mean, want := sum/maskN, 255*math.Pow(float64(v)/255, 2.2)
		if math.Abs(mean-want) > 2.5 {
			t.Fatalf("flat %d: mean light %.2f, want %.2f (levels %v)", v, mean, want, c)
		}
	}
}

// A ramp across the frame uses all four levels, keeps its mean, and two runs
// give the same picture.
func TestBlueDitherOfARampUsesAllFourLevelsAndKeepsItsMean(t *testing.T) {
	values := [4]int32{255, 180, 89, 0}
	var g [w * h]int32
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			g[y*w+x] = int32(x * 255 / (w - 1))
		}
	}
	a, b := g, g
	la, lb := quantiseBlue(&a, values, 1, blueMask()), quantiseBlue(&b, values, 1, blueMask())
	if la != lb {
		t.Fatal("two runs differ")
	}
	var hist [4]int
	var sum, want float64
	for i, l := range la {
		hist[l]++
		sum += float64(values[l])
		want += float64(g[i])
	}
	for l, n := range hist {
		if n < w*h/20 {
			t.Fatalf("level %d has %d pixels, under 5 %% of the frame (%v)", l, n, hist)
		}
	}
	if math.Abs(sum-want)/want > 0.005 {
		t.Fatalf("mean reflectance %.2f, want %.2f", sum/(w*h), want/(w*h))
	}
}

// Outside the targets' range a pixel is the white or the black level.
func TestBlueLevelClampsToWhiteAndBlack(t *testing.T) {
	values := [4]int32{255, 180, 89, 0}
	light := [4]float64{float64(values[0]), float64(values[1]), float64(values[2]), float64(values[3])}
	for _, c := range []struct {
		l    float64
		t    float64
		want uint8
	}{{255, 0.01, 0}, {300, 0.5, 0}, {0, 0.99, 3}, {-5, 0.5, 3}, {180, 0.999, 1}, {179.9, 0.001, 2}} {
		if got := blueLevel(c.l, light, c.t); got != c.want {
			t.Fatalf("blueLevel(%v, t=%v) = %d, want %d", c.l, c.t, got, c.want)
		}
	}
}

// The default is blue noise at glassLevels, the one constant; fs at the nominal
// targets is the method the picture had, and is still quantise.
func TestDefaultsAreBlueNoiseAtGlassLevelsAndFSIsStillQuantise(t *testing.T) {
	o := defaults()
	if o.method != "bluenoise" || o.values != [4]int32{255, 180, 89, 0} {
		t.Fatalf("defaults %+v", o)
	}
	if p, err := parseOptions("", "bluenoise", 2.2); err != nil || p != o {
		t.Fatalf("flag defaults give %+v, %v, want %+v", p, err, o)
	}
	fs := fsOptions()
	if p, err := parseOptions("", "fs", 2.2); err != nil || p != fs || fs.values != [4]int32{255, 170, 85, 0} {
		t.Fatalf("fs flag defaults give %+v, %v, want %+v", p, err, fs)
	}
	var g [w * h]int32
	for i := range g {
		g[i] = int32(i * 7 % 256)
	}
	a, b := g, g
	if quantiseWith(&a, fs) != quantise(&b) {
		t.Fatal("fs is not quantise")
	}
}

func TestOptionsRefuseWhatTheyCannotUse(t *testing.T) {
	for _, c := range []struct {
		levels, method string
		gamma          float64
	}{
		{"255,180,89", "fs", 2.2}, {"255,180,180,0", "fs", 2.2}, {"255,180,89,300", "fs", 2.2},
		{"0,89,180,255", "fs", 2.2}, {"255,180,89,0", "atkinson", 2.2}, {"255,180,89,0", "bluenoise", 0.5},
	} {
		if _, err := parseOptions(c.levels, c.method, c.gamma); err == nil {
			t.Fatalf("%+v was accepted", c)
		}
	}
	if o, err := parseOptions("255,180,89,0", "bluenoise", 2.2); err != nil || o.values != [4]int32{255, 180, 89, 0} || o.method != "bluenoise" {
		t.Fatalf("a good set gives %+v, %v", o, err)
	}
}

// The preview writes the current picture, the new one and the labelled pair.
func TestPreviewsAreWrittenAndTheComparisonHasBothPictures(t *testing.T) {
	src := image.NewNRGBA(image.Rect(0, 0, 2400, 2400))
	for y := 0; y < 2400; y++ {
		for x := 0; x < 2400; x++ {
			v := uint8((x + y) * 255 / 4800)
			src.SetNRGBA(x, y, color.NRGBA{v, v, v, 255})
		}
	}
	dir := t.TempDir()
	o, _ := parseOptions("255,180,89,0", "bluenoise", 2.2)
	if err := writePreviews(src, dir, o); err != nil {
		t.Fatal(err)
	}
	for name, dims := range map[string]image.Point{
		"earthrise-before.png":                   {w, h},
		"earthrise-after-provisional.png":        {w, h},
		"earthrise-before-after-provisional.png": {2 * w, 20 + h},
	} {
		f, err := os.Open(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		im, err := png.Decode(f)
		f.Close()
		if err != nil {
			t.Fatal(err)
		}
		if got := im.Bounds().Size(); got != dims {
			t.Fatalf("%s is %v, want %v", name, got, dims)
		}
		// Each half is drawn at the targets it was dithered to: the before at
		// 255/170/85/0, the after at 255/180/89/0.
		g := im.(*image.Gray)
		for y := 0; y < im.Bounds().Dy(); y++ {
			if name == "earthrise-before-after-provisional.png" && y < 20 {
				continue
			}
			for x := 0; x < im.Bounds().Dx(); x++ {
				p := g.GrayAt(x, y).Y
				set := [4]uint8{255, 180, 89, 0}
				if name == "earthrise-before.png" || (name == "earthrise-before-after-provisional.png" && x < w) {
					set = [4]uint8{255, 170, 85, 0}
				}
				if p != set[0] && p != set[1] && p != set[2] && p != set[3] {
					t.Fatalf("%s (%d,%d) has grey %d, not one of %v", name, x, y, p, set)
				}
			}
		}
	}
}
