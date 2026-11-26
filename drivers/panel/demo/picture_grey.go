package demo

import (
	"errors"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// Scene 3, Picture, in four greys (ux/PANEL-DEMO.md): the same Earthrise crop
// quantised to four levels, shipped as two 15,000-byte planes (pictureGreyOld,
// pictureGreyNew) written by internal/genpicture -mode grey. Each pixel's two
// plane bits are the pair state the controller picks one of its tables by:
// greyPair is the one level-to-pair table, so if the ladder (PANEL-LADDER-1)
// finds the greys in another order that table is the only line to change.
//
// The scene enters with one four-grey refresh (Show.Grey: five tables from
// NewGreyTables, two planes, one refresh, 638 ms with the default drive), shows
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

// GreyDrive is the drive of the four-grey refresh in the ladder's own
// parameters (PANEL-GRAY-3, section 4): the refresh plays N controller frames in
// all, and each grey pair drives toward black for D frames then holds (GND) for
// the rest: the WB pair (light grey) D1 frames, BW (dark grey) D2, BB (black) D3,
// WW none. N runs 1 to 63 (the 6-bit frame field of a phase byte) and each D
// from 0 to N.
type GreyDrive struct{ N, D1, D2, D3 int }

// defaultGreyDrive is the ladder's setting for the Earthrise: N = 24 frames,
// which takes 163 + 19.8 N = 638 ms, measured in PANEL-LADDER-3 (esp32cam,
// verification/PANEL-LADDER-3-CAM.md). Levels read off the glass, normalised
// with white at about 1.10, by frames of drive d:
//
//	table          d=1   2     3     4     6     12    24    30
//	23 WB (light)  0.79  0.51        0.23  0.16              0.07
//	22 BW (dark)         0.55        0.30                    0.15
//	24 BB (black)  0.76        0.29        0.11  0.08  0.03  0.03
//
// Light is 0.79 (D1 = 1, measured), dark about 0.42 (D2 = 3, interpolated
// between d = 2 and d = 4 on table 22) and black 0.03 (D3 = 24, measured): gaps
// of about 0.31, 0.37 and 0.39. If the photograph shows the dark too close to
// the light, the fallback is D2 = 4 (0.30, measured).
var defaultGreyDrive = GreyDrive{N: 24, D1: 1, D2: 3, D3: 24}

// ErrGreyDrive means a GreyDrive is out of range.
var ErrGreyDrive = errors.New("demo: grey drive out of range")

// NewGreyTables builds the five tables of the four-grey refresh, 0x20 to 0x24
// (VCOM, WW, BW, WB, BB), in the shipped form (PANEL-GRAY-6 note): one 6-byte
// group each. Byte 0 is 0x01, which makes the chip read the phase bytes at one
// frame each (a 0 there reads the counts in a unit of about 100 frames); bytes
// 1 to 4 are phase bytes (level in bits 7-6, 01 VDH, 00 GND; frames in bits
// 5-0); byte 5 is a repeat of 1, never 0, which ends the refresh. All five play
// N frames: they run in lockstep on one refresh, so none may be shorter, and the
// GND phase pads the drives. VCOM and WW are `01 N 00 00 00 01` (no drive); each
// other table is `01 (0x40|D) (N-D) 00 00 01` for its D, and a D of 0 is
// `01 N 00 00 00 01`. The rest of each 42 bytes is zero. There is one builder:
// this is drivers/panel's LadderTables. Refresh time is
// 163 + 19.8 N ms (measured in PANEL-LADDER-3).
func NewGreyTables(d GreyDrive) ([5][42]byte, error) {
	t, err := panel.LadderTables(d.N, d.D1, d.D2, d.D3)
	if err != nil {
		return t, ErrGreyDrive
	}
	return t, nil
}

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
