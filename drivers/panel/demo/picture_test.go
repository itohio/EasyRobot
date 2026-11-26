package demo

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"
)

func pictureFrame(t testing.TB) []byte { return renderScene(t, ScenePicture) }

func TestPictureBitmapIsOneFrame(t *testing.T) {
	if len(pictureBits) != 15000 || RowBytes*Height != 15000 {
		t.Fatalf("the bitmap is %d bytes, want 15000", len(pictureBits))
	}
}

func TestPictureHairlineIsBlackOverTheWholeHeight(t *testing.T) {
	buf := pictureFrame(t)
	for y := range Height {
		if !isBlack(buf, 200, y) {
			t.Fatalf("x 200 is white at y %d", y)
		}
	}
	// and it is a hairline: the columns beside it are not all black
	for _, x := range []int{199, 201} {
		n := 0
		for y := range Height {
			if isBlack(buf, x, y) {
				n++
			}
		}
		if n > Height*3/4 {
			t.Fatalf("column %d is black in %d of %d rows: the line is not one pixel", x, n, Height)
		}
	}
}

// No title band, rule or footer: the frame is the bitmap and nothing else.
func TestPictureDrawsNoFurniture(t *testing.T) {
	if !bytes.Equal(pictureFrame(t), []byte(pictureBits)) {
		t.Fatal("the Picture frame differs from the bitmap: something is drawn over it")
	}
}

func TestPictureMatchesItsGolden(t *testing.T) {
	path := filepath.Join("testdata", "scene3.png")
	got := pictureFrame(t)
	if os.Getenv("DEMO_UPDATE_GOLDEN") != "" {
		if err := os.WriteFile(path, framePNG(got), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("golden %s: %v", path, err)
	}
	want, err := unpackPNG(data)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Fatalf("the Picture render differs from %s", path)
	}
}

func TestPictureRowAllocatesNothing(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(ScenePicture)
	row := make([]byte, RowBytes)
	if n := allocsPerRun(20, func() {
		for y := range Height {
			r.Row(y, row)
		}
	}); n != 0 {
		t.Fatalf("a Picture frame allocates %v times, want 0", n)
	}
}

// The footer ticks are ux's run numbers: Title 1, Type 2, Picture 3, Widgets
// 4, Life 5, Boids 6. Widgets is not built, so tick 4 is never the filled one.
func TestFooterTicksFollowTheRunNumbers(t *testing.T) {
	for _, c := range []struct{ scene, tick int }{
		{SceneTitle, 1}, {SceneType, 2}, {SceneLife, 5}, {SceneBoids, 6},
	} {
		buf := renderScene(t, c.scene)
		for tick := 1; tick <= tickCount; tick++ {
			x := tickX0 + tickPitch*(tick-1)
			_, n := inkBox(buf, x, tickY, x+tickW-1, tickY+tickH-1)
			if filled := n == tickW*tickH; filled != (tick == c.tick) {
				t.Fatalf("scene %d: tick %d filled=%v, want tick %d filled", c.scene, tick, filled, c.tick)
			}
		}
	}
}
