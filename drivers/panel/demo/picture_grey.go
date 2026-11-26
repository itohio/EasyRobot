package demo

// Scene 3, Picture, in four greys (ux/PANEL-DEMO.md): the same Earthrise crop
// quantised to four levels, shipped as two 15,000-byte planes (pictureGreyOld,
// pictureGreyNew) written by internal/genpicture -mode grey. Each pixel's two
// plane bits are the pair state the controller picks one of its tables by:
// uc8179.GreyPair is the one level-to-pair table, so if the ladder (PANEL-LADDER-1)
// finds the greys in another order that table is the only line to change.
//
// The scene enters with one four-grey refresh (Show.Grey: five tables from
// uc8179.GreyTables, two planes, one refresh, 638 ms with the default drive), shows
// the clean picture for 10 s (full bleed), then makes one more four-grey refresh
// whose bottom band, y 256-299, is the ramp in a white band of its own with no
// picture in it: a 2 px black rule at y 256-257, then four 64×28 patches with a
// 1 px black border, white, light, dark, black, 12 px apart, with their names
// under them in font8x8, so the levels can be checked against flat patches and
// do not blend with the image. Dwell 16 s, two slow updates, no partial one.
//
// pictureFourGrey chooses this scene or the split dither of picture.go, which
// stays as the fallback (and is what runs when a Show has no Grey function).
//go:generate go run ./internal/genpicture -mode grey -src $EARTHRISE_JPG -out picture_grey_data.go

const pictureFourGrey = true

// Timing of the four-grey scene.
const (
	greyRampMs  = 10_000 // the clean picture, then the ramp
	greyDwellMs = 16_000
)

// SetRamp says whether the four-grey planes carry the ramp strip.
func (r *Renderer) SetRamp(on bool) { r.ramp = on }

// GreyRow fills row y of one of the four-grey planes (0: the plane for 0x10,
// 1: the plane for 0x13) as the driver's four-grey refresh asks for it: the
// picture's row, with the ramp strip over x 0–191 in the strip's rows when the
// ramp is on. It allocates nothing.
func (r *Renderer) GreyRow(plane, y int, dst []byte) {
	pic, strip := pictureGreyOld, rampOld
	if plane != 0 {
		pic, strip = pictureGreyNew, rampNew
	}
	copy(dst, pic[y*RowBytes:(y+1)*RowBytes])
	if r.ramp && y >= rampY0 && y < rampY0+rampRows {
		copy(dst[:rampBytes], strip[(y-rampY0)*rampBytes:(y-rampY0+1)*rampBytes])
	}
}
