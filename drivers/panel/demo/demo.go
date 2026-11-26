// Package demo draws the CrowPanel demo's scenes into a 400×300 1-bit frame
// with tinygui's framebuffer, a band of rows at a time, and hands the panel
// driver the packed rows it asks for.
//
// The faces are tinyfont's (see Face): FreeSans from 24 pt down, then the
// proggy and Picopixel small faces; the wordmark is a 24 pt face at ×2.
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

// Layout of scene 1 and the common furniture (ux/PANEL-DEMO.md). Baselines
// are the y of the bottom of a letter with no descender.
const (
	titleX, titleBase   = 8, 18 // scene name, Title; the descenders stay above the rule
	ruleY, ruleH        = 26, 2 // the rule under the title band
	tickX0, tickPitch   = 8, 14 // footer ticks
	tickY, tickW, tickH = 288, 10, 6
	footerBase          = 296 // footer word, Small
	footerRight         = 392 // footer word ends here
	frameX0, frameY0    = 4, 32
	frameX1, frameY1    = 395, 282 // inclusive
	frameT              = 2
	markBase            = 150 // abugaga, Wordmark
	subBase             = 196 // e-paper demo, Size16
	idBase              = 210 // build id line, Small
	tickCount           = 6
)

// Strings, made once.
const (
	wordmark   = "abugaga"
	subtitle   = "e-paper demo"
	footerWord = "rotary: scene · confirm: pause"
	spec       = " · 400×300 · 1 bit"
)

// Renderer holds the band and the strings. The zero value needs Init.
type Renderer struct {
	pix    [Width * bandRows]uint16
	band   *framebuffer.RGB565
	blocks blockDisplay
	y0     int // first row the band holds; -1 before the first draw
	scene  int // SceneTitle or SceneType: the scene Row draws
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
		r.draw()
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

// The scenes, in run order.
const (
	SceneTitle = iota
	SceneType
	Scenes
)

// SetScene selects the scene Row draws next; the band is redrawn on the next
// Row.
func (r *Renderer) SetScene(scene int) {
	r.scene = scene
	r.y0 = -1
}

// draw draws the selected scene with its furniture into the band (the
// framebuffer clips to the rows it holds).
func (r *Renderer) draw() {
	r.band.FillScreen(white)
	switch r.scene {
	case SceneType:
		r.drawType()
	default:
		r.drawTitle()
	}
}

// drawTitle draws scene 1.
func (r *Renderer) drawTitle() {
	f := r.band
	r.drawFurniture("Title", SceneTitle)
	_ = f.FillRectangle(frameX0, frameY0, frameX1-frameX0+1, frameT, black)
	_ = f.FillRectangle(frameX0, frameY1-frameT+1, frameX1-frameX0+1, frameT, black)
	_ = f.FillRectangle(frameX0, frameY0, frameT, frameY1-frameY0+1, black)
	_ = f.FillRectangle(frameX1-frameT+1, frameY0, frameT, frameY1-frameY0+1, black)
	r.drawText(&Wordmark, Wordmark.centreX(wordmark), markBase, wordmark, black)
	r.drawText(&Size16, Size16.centreX(subtitle), subBase, subtitle, black)
	r.drawText(&Small, Small.centreX(r.idLine), idBase, r.idLine, black)
}

// drawFurniture draws what every scene shares: the scene's name in the title
// band, the 2 px rule, and the footer with tickCount ticks (the one at index
// on is filled) and the buttons' word at the right.
func (r *Renderer) drawFurniture(name string, on int) {
	f := r.band
	r.drawText(&Title, titleX, titleBase, name, black)
	_ = f.FillRectangle(0, ruleY, Width, ruleH, black)
	for i := range tickCount {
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
	r.drawText(&Small, Small.rightX(footerWord, footerRight), footerBase, footerWord, black)
}
