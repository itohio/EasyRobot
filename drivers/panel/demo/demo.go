// Package demo draws the CrowPanel demo's scenes into a 400×300 1-bit frame
// with tinygui's framebuffer, a band of rows at a time, and hands the panel
// driver the packed rows it asks for.
//
// The face is font8x8 (public domain), scaled by an integer factor: tinygui
// ships no font data of its own, and tinyfont, which it uses, is not in this
// module's go.mod.
package demo

import (
	"image/color"

	"github.com/itohio/tinygui/examples/framebuffer"
)

// The glass, as the panel driver has it.
const (
	Width    = 400
	Height   = 300
	RowBytes = Width / 8
)

// bandRows is how many rows one RGB565 band holds: 400×30×2 = 24 KB.
const bandRows = 30

var (
	white = color.RGBA{R: 255, G: 255, B: 255, A: 255}
	black = color.RGBA{R: 0, G: 0, B: 0, A: 255}
)

// white565 is a white pixel as the framebuffer stores it.
var white565 = framebuffer.To565(white)

// Layout of scene 1 and the common furniture (ux/PANEL-DEMO.md).
const (
	titleX, titleTop    = 8, 4  // scene name, 16 px letters (scale 2)
	ruleY, ruleH        = 26, 2 // the rule under the title band
	tickX0, tickPitch   = 8, 14 // footer ticks
	tickY, tickW, tickH = 288, 10, 6
	footerTop           = 288 // footer word, 8 px letters
	footerRight         = 392 // footer word ends here
	frameX0, frameY0    = 4, 32
	frameX1, frameY1    = 395, 282 // inclusive
	frameT              = 2
	markScale           = 6   // abugaga: 8×8 face × 6 = 48 px letters
	markBaseline        = 150 // bottom of the letters' baseline row
	subScale, subTop    = 2, 180
	idTop               = 200
	sceneCount          = 6
)

// Strings, made once.
const (
	sceneName  = "Title"
	wordmark   = "abugaga"
	subtitle   = "e-paper demo"
	footerWord = "rotary: scene · confirm: pause"
	spec       = " · 400×300 · 1 bit"
)

// Renderer holds the band and the strings. The zero value needs Init.
type Renderer struct {
	pix    [Width * bandRows]uint16
	band   *framebuffer.RGB565
	y0     int // first row the band holds; -1 before the first draw
	idLine string
}

// Init sets the renderer up: the band over its buffer and the build-id line.
// It is the only place that allocates.
func (r *Renderer) Init(buildID string) {
	r.band = framebuffer.NewBand(Width, Height, bandRows, r.pix[:], nil)
	r.y0 = -1
	r.idLine = buildID + spec
}

// Row fills row y of the frame (bit 7 the leftmost pixel, bit 1 white, 0
// black), as the panel driver's row callback wants it. Rows may come in any
// order; the band is redrawn when y leaves it. It allocates nothing.
func (r *Renderer) Row(y int, dst []byte) {
	if y < r.y0 || y >= r.y0+bandRows || r.y0 < 0 {
		r.y0 = y / bandRows * bandRows
		r.band.SetY0(int16(r.y0))
		r.draw(r.band)
	}
	line := r.pix[(y-r.y0)*Width : (y-r.y0+1)*Width]
	for i := range dst {
		var b byte
		for bit, p := range line[i*8 : i*8+8] {
			if p == white565 {
				b |= 0x80 >> bit
			}
		}
		dst[i] = b
	}
}

// draw draws scene 1 with its furniture into the band (the framebuffer clips
// to the rows it holds).
func (r *Renderer) draw(f *framebuffer.RGB565) {
	f.FillScreen(white)
	drawFurniture(f, sceneName, 0)
	_ = f.FillRectangle(frameX0, frameY0, frameX1-frameX0+1, frameT, black)
	_ = f.FillRectangle(frameX0, frameY1-frameT+1, frameX1-frameX0+1, frameT, black)
	_ = f.FillRectangle(frameX0, frameY0, frameT, frameY1-frameY0+1, black)
	_ = f.FillRectangle(frameX1-frameT+1, frameY0, frameT, frameY1-frameY0+1, black)
	drawText(f, centred(wordmark, markScale), markBaseline-7*markScale, wordmark, markScale, black)
	drawText(f, centred(subtitle, subScale), subTop, subtitle, subScale, black)
	drawText(f, centred(r.idLine, 1), idTop, r.idLine, 1, black)
}

// centred is the x that centres s on x 200.
func centred(s string, scale int) int { return Width/2 - textWidth(s, scale)/2 }

// drawFurniture draws what every scene shares: the scene's name in the title
// band, the 2 px rule, and the footer with sceneCount ticks (the one at index
// on is filled) and the buttons' word at the right.
func drawFurniture(f *framebuffer.RGB565, name string, on int) {
	drawText(f, titleX, titleTop, name, 2, black)
	_ = f.FillRectangle(0, ruleY, Width, ruleH, black)
	for i := range sceneCount {
		x := tickX0 + tickPitch*i
		if i == on {
			_ = f.FillRectangle(int16(x), tickY, tickW, tickH, black)
			continue
		}
		_ = f.FillRectangle(int16(x), tickY, tickW, 1, black)
		_ = f.FillRectangle(int16(x), tickY+tickH-1, tickW, 1, black)
		_ = f.FillRectangle(int16(x), tickY, 1, tickH, black)
		_ = f.FillRectangle(int16(x+tickW-1), tickY, 1, tickH, black)
	}
	drawText(f, footerRight-textWidth(footerWord, 1), footerTop, footerWord, 1, black)
}
