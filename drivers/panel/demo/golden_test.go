package demo

import (
	"bytes"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"testing"
)

// The golden renders: scene 1 and scene 2 at 400×300, one PNG each under
// testdata/, made once from the reviewed renders. The test draws each scene
// through Row (the build id is testBuildID) and compares the packed frame with
// the golden's, byte for byte, so a wrong glyph, a moved pixel or a changed
// wrap fails it. The camera cannot resolve text under about 10 px, so the 8 px
// lines (footer word, size labels, id line) and the 5 px lines (the 5 px
// specimen and the paragraph) are judged here, not by a photo.
//
// To remake a golden after a reviewed change, run with DEMO_UPDATE_GOLDEN=1
// and look at the PNGs before committing them.
var goldens = []struct {
	name string
	view View
}{
	{"scene1.png", View{Scene: SceneTitle}},
	{"scene2.png", View{Scene: SceneType}},
	{"menu-row1.png", View{Scene: SceneMenu, Row: 0}},
	{"menu-row2.png", View{Scene: SceneMenu, Row: 1}},
	{"scene1-paused.png", View{Scene: SceneTitle, Paused: true}},
}

// framePNG is the packed frame as a 400×300 grayscale PNG.
func framePNG(buf []byte) []byte {
	img := image.NewGray(image.Rect(0, 0, Width, Height))
	for y := range Height {
		for x := range Width {
			v := uint8(255)
			if isBlack(buf, x, y) {
				v = 0
			}
			img.SetGray(x, y, color.Gray{Y: v})
		}
	}
	var out bytes.Buffer
	if err := png.Encode(&out, img); err != nil {
		panic(err)
	}
	return out.Bytes()
}

// unpackPNG reads a golden PNG back into the packed frame.
func unpackPNG(data []byte) ([]byte, error) {
	img, err := png.Decode(bytes.NewReader(data))
	if err != nil {
		return nil, err
	}
	if b := img.Bounds(); b.Dx() != Width || b.Dy() != Height {
		return nil, fmt.Errorf("golden is %dx%d, want %dx%d", b.Dx(), b.Dy(), Width, Height)
	}
	buf := make([]byte, RowBytes*Height)
	for y := range Height {
		for x := range Width {
			r, _, _, _ := img.At(x, y).RGBA()
			if r >= 0x8000 {
				buf[y*RowBytes+x/8] |= 0x80 >> (x % 8)
			}
		}
	}
	return buf, nil
}

func TestScenesMatchTheGoldenRenders(t *testing.T) {
	update := os.Getenv("DEMO_UPDATE_GOLDEN") != ""
	for _, g := range goldens {
		path := filepath.Join("testdata", g.name)
		got := renderView(t, g.view)
		if update {
			if err := os.MkdirAll("testdata", 0o755); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(path, framePNG(got), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("golden %s: %v (make it with DEMO_UPDATE_GOLDEN=1 after reviewing the render)", path, err)
		}
		want, err := unpackPNG(data)
		if err != nil {
			t.Fatalf("golden %s: %v", path, err)
		}
		if !bytes.Equal(got, want) {
			diff, fx, fy := 0, -1, -1
			for y := range Height {
				for x := range Width {
					if isBlack(got, x, y) != isBlack(want, x, y) {
						if diff == 0 {
							fx, fy = x, y
						}
						diff++
					}
				}
			}
			t.Fatalf("%s: the render differs from %s in %d pixels, the first at (%d,%d)", g.name, path, diff, fx, fy)
		}
	}
}

// The golden PNGs hold what they claim: 400×300 and not blank.
func TestGoldenFilesAreFrames(t *testing.T) {
	if os.Getenv("DEMO_UPDATE_GOLDEN") != "" {
		t.Skip("goldens are being remade")
	}
	for _, g := range goldens {
		data, err := os.ReadFile(filepath.Join("testdata", g.name))
		if err != nil {
			t.Fatal(err)
		}
		buf, err := unpackPNG(data)
		if err != nil {
			t.Fatal(err)
		}
		black := 0
		for y := range Height {
			for x := range Width {
				if isBlack(buf, x, y) {
					black++
				}
			}
		}
		if black < 3000 {
			t.Fatalf("%s holds %d black pixels, want a drawn frame", g.name, black)
		}
	}
}
