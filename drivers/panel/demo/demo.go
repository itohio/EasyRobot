// Package demo draws the CrowPanel demo's scenes into a 400×300 1-bit frame
// with tinygui's framebuffer, a band of rows at a time, and hands the panel
// driver the packed rows it asks for.
//
// The faces are tinyfont's FreeSans and Picopixel and the public-domain
// font8x8 (see Face); the wordmark is an 18 pt face at ×2.
package demo

import (
	"image/color"

	ui "github.com/itohio/tinygui"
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
	markBase            = 150 // EasyRobot, Wordmark
	subBase             = 196 // e-paper demo, Size16
	idBase              = 210 // build id line, Small
	tickCount           = 6

	// The pause mark: two bars left of the paused hint.
	pauseBar1X, pauseBar2X          = 160, 168
	pauseBarY, pauseBarW, pauseBarH = 288, 4, 10
)

// Strings, made once.
const (
	wordmark   = "EasyRobot"
	subtitle   = "e-paper demo"
	footerWord = "rotary: scene · confirm: pause"
	pausedWord = "paused · confirm: resume"
	menuWord   = "rotary: move · confirm: open"
	spec       = " · 400×300 · 1 bit"
)

// Renderer holds the band and the strings. The zero value needs Init.
type Renderer struct {
	pix    [Width * bandRows]uint16
	band   *framebuffer.RGB565
	blocks blockDisplay
	y0     int  // first row the band holds; -1 before the first draw
	view   View // what Row draws
	life   Life
	ramp   bool // the four-grey Picture's planes carry the ramp strip
	boids  Boids
	plate  plate
	ctx    ui.ContextImpl // the widgets' drawing context, reused
	old    bool           // Life only: the band holds the generation before the last step
	menu   *menuPage
	idLine string
}

// View is what a frame shows: a scene (or the menu page), whether the pause
// mark is on, and, on the menu page, which row is selected.
type View struct {
	Scene  int
	Paused bool
	Row    int
}

// Init sets the renderer up: the band over its buffer and the build-id line.
// It is the only place that allocates.
func (r *Renderer) Init(buildID string) {
	r.band = framebuffer.NewBand(Width, Height, bandRows, r.pix[:], nil)
	r.y0 = -1
	r.idLine = buildID + spec
	r.menu = newMenuPage()
	r.plate.init()
}

// Row fills row y of the frame (bit 7 the leftmost pixel, bit 1 white, 0
// black), as the panel driver's row callback wants it. Rows may come in any
// order; the band is redrawn when y leaves it. It allocates nothing.
func (r *Renderer) Row(y int, dst []byte) {
	r.setGeneration(false)
	r.row(y, dst)
}

// OldRow is Row for the generation before the last Life step: the old plane
// of a partial update. Other scenes have no earlier generation, so it is the
// same as Row.
func (r *Renderer) OldRow(y int, dst []byte) {
	r.setGeneration(true)
	r.row(y, dst)
}

// setGeneration selects the Life generation the band shows; a change redraws it.
func (r *Renderer) setGeneration(old bool) {
	if r.old != old {
		r.old = old
		r.y0 = -1
	}
}

func (r *Renderer) row(y int, dst []byte) {
	if r.view.Scene == ScenePicture {
		pictureRow(y, dst)
		return
	}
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
	ScenePicture
	SceneWidgets
	SceneLife
	SceneBoids
	Scenes
)

// SceneMenu is the menu page, a scene that is not in the run.
const SceneMenu = Scenes

// SetView selects what Row draws next; the band is redrawn on the next Row
// when the view changed. It does not start a visit: see SetScene.
func (r *Renderer) SetView(v View) {
	if v != r.view || r.y0 < 0 {
		r.view = v
		r.y0 = -1
	}
}

// SetScene starts a visit of scene, running: the band is redrawn, entering Life
// puts the next seed on the field, in turn, and entering Boids restarts the
// flock.
func (r *Renderer) SetScene(scene int) {
	r.old = false
	r.ramp = false
	switch scene {
	case SceneLife:
		r.life.Load(r.life.visit % Seeds)
		r.life.visit++
	case SceneBoids:
		r.boids.Reset()
	case SceneWidgets:
		r.plate.reset()
	}
	r.view = View{Scene: scene}
	r.y0 = -1
}

// SelectSeed puts seed s on the Life field as generation 0 without counting a
// visit.
func (r *Renderer) SelectSeed(s int) {
	r.life.Load(s)
	r.y0 = -1
}

// StepBoids runs one flock step; Row then draws it and OldRow the one before.
// It allocates nothing.
func (r *Renderer) StepBoids() {
	r.boids.Step()
	r.y0 = -1
}

// StepLife runs one Life generation; Row then draws it and OldRow the one
// before. It allocates nothing.
func (r *Renderer) StepLife() {
	r.life.Step()
	r.y0 = -1
}

// draw draws the selected scene with its furniture into the band (the
// framebuffer clips to the rows it holds).
func (r *Renderer) draw() {
	r.band.FillScreen(white)
	switch r.view.Scene {
	case SceneType:
		r.drawType()
	case SceneMenu:
		r.drawMenu()
	case SceneLife:
		r.drawLife()
	case SceneBoids:
		r.drawBoids()
	case SceneWidgets:
		r.drawWidgets()
	default:
		r.drawTitle()
	}
}

// drawTitle draws scene 1.
func (r *Renderer) drawTitle() {
	f := r.band
	r.drawFurniture("Title", SceneTitle, footerWord)
	_ = f.FillRectangle(frameX0, frameY0, frameX1-frameX0+1, frameT, black)
	_ = f.FillRectangle(frameX0, frameY1-frameT+1, frameX1-frameX0+1, frameT, black)
	_ = f.FillRectangle(frameX0, frameY0, frameT, frameY1-frameY0+1, black)
	_ = f.FillRectangle(frameX1-frameT+1, frameY0, frameT, frameY1-frameY0+1, black)
	r.drawText(&Wordmark, Wordmark.centreX(wordmark), markBase, wordmark, black)
	r.drawText(&Size16, Size16.centreX(subtitle), subBase, subtitle, black)
	r.drawText(&Small, Small.centreX(r.idLine), idBase, r.idLine, black)
}

// sceneTick is the footer tick each scene fills, counted from 0: ux's run
// numbers (Title 1, Type 2, Picture 3, Widgets 4, Life 5, Boids 6), not the
// list position. The Picture has no footer; its entry (tick 2) serves the menu
// page and a footer it may get later, and a test pins every entry.
var sceneTick = [Scenes]int{SceneTitle: 0, SceneType: 1, ScenePicture: 2, SceneWidgets: 3, SceneLife: 4, SceneBoids: 5}

// drawFurniture draws what every scene shares: the scene's name in the title
// band, the 2 px rule, and the footer with tickCount ticks (the one of scene
// is filled) and the hint at the right. When the view is paused, the hint is
// the paused hint and two bars stand left of it.
func (r *Renderer) drawFurniture(name string, scene int, hint string) {
	on := sceneTick[scene]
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
	if r.view.Paused {
		hint = pausedWord
		_ = f.FillRectangle(pauseBar1X, pauseBarY, pauseBarW, pauseBarH, black)
		_ = f.FillRectangle(pauseBar2X, pauseBarY, pauseBarW, pauseBarH, black)
	}
	r.drawText(&Small, Small.rightX(hint, footerRight), footerBase, hint, black)
}

// drawMenu draws the menu page: title band Scenes, the page built on tinygui's
// Navigator and widgets (menu.go) with the view's row selected, and the menu's
// footer hint. The selected row's tick is filled.
func (r *Renderer) drawMenu() {
	r.drawFurniture("Scenes", r.view.Row, menuWord)
	r.menu.draw(r.band, r.view.Row)
}
