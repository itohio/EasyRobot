package demo

import (
	"image/color"

	ui "github.com/itohio/tinygui"
	"github.com/itohio/tinygui/widget"
)

// Scene 4, Widgets (ux/PANEL-DEMO.md): tinygui's own showcase on the plate,
// drawn by tinygui's widgets into the band through a ui.Context.
//
// tinygui widgets used: widget.Label (the list rows, the percent), widget.Toggle
// (the two check marks and the three radio rows), widget.Ring (the dial's
// arc), widget.Gauge (the bar's fill) and widget.Scope (the chart's trace).
// What tinygui has no widget for is drawn here: the selected row's inversion,
// the dial's ticks and needle, the bar's outline and the chart's axes.
//
// The bar fills 0 → 33 → 66 → 100 % in three steps; each step is a whole-window
// partial update (Show), and the rest of the plate does not change.
const (
	listX, listY     = 16, 36
	listW, listH     = 175, 18
	listPitch        = 20
	listSel          = 1 // the inverted row
	checkY0, checkDy = 144, 16
	radioY0, radioDy = 180, 16
	rowH             = 14 // check and radio rows

	gaugeX, gaugeY = 300, 110 // the dial's centre
	ringDia        = 104
	ringThick      = 8
	tickR0, tickR1 = 55, 59 // ticks run to a 120 px dial
	needleLen      = 38
	dialStart      = -135 // degrees clockwise from 12 o'clock at 0 %
	dialSweep      = 270
	dialPct        = 70

	barX, barY = 210, 200
	barW, barH = 160, 16
	pctX, pctY = 210, 183 // the percent's box; its baseline is pctY+13

	chartAxisX, chartAxisY = 18, 276
	chartX, chartTop       = 20, 232
	chartW, chartH         = 364, 42
)

// listRows are the five rows of the list; listSel is shown inverted.
var listRows = [5]string{"Label", "Ring", "Toggle", "Gauge", "Scope"}

// chartSamples are the chart's 24 points.
var chartSamples = [24]uint16{12, 18, 16, 26, 34, 30, 42, 50, 46, 58, 64, 60, 52, 56, 70, 78, 74, 66, 72, 84, 80, 88, 82, 92}

// barSteps are the bar's percent after 0 to 3 steps, and its text.
var (
	barSteps = [4]int{0, 33, 66, 100}
	barText  = [4]string{"0%", "33%", "66%", "100%"}
)

// widgetSteps is how many partial updates the scene makes: the bar's three steps.
const widgetSteps = len(barSteps) - 1

// tickDir is the unit direction (256 = 1) of the dial's 11 ticks, every 10 %,
// from -135° to 135° clockwise from 12 o'clock: {sin, -cos} in screen y.
var tickDir = [11][2]int16{
	{-181, 181}, {-243, 79}, {-253, -40}, {-207, -150}, {-116, -228}, {0, -256},
	{116, -228}, {207, -150}, {253, -40}, {243, 79}, {181, 181},
}

// gaugeAngle is the dial's needle angle for pct, in degrees clockwise from 12.
func gaugeAngle(pct int) int { return dialStart + pct*dialSweep/100 }

// plate holds the widgets and what they show.
type plate struct {
	steps   int // bar steps taken
	shown   int // the step the band draws (steps, or one less for the old plane)
	barPct  int
	ringVal int // the ring's value out of 1000: the 270° sweep is 750

	checkOn [2]bool
	radioAt int

	list   [len(listRows)]*widget.Label
	checks [2]*widget.Toggle
	radios [3]*widget.Toggle
	ring   *widget.Ring[int]
	bar    *widget.Gauge[int]
	pct    *widget.Label
	chart  *widget.Scope
}

// init makes the widgets. It is the only place that allocates.
func (p *plate) init() {
	p.ringVal = dialPct * dialSweep / 100 * 1000 / 360 // 70 % of the sweep, out of a whole turn of 1000
	p.checkOn = [2]bool{true, false}
	p.radioAt = 0
	for i := range p.list {
		p.list[i] = widget.NewLabel(listW-8, 14, Size10.Font, func() string { return listRows[i] }, black)
	}
	checkText := [2][2]string{{"[x] Enable", "[ ] Enable"}, {"[x] Invert", "[ ] Invert"}}
	for i := range p.checks {
		p.checks[i] = widget.NewToggle(listW, rowH, Small.Font, black, checkText[i][0], checkText[i][1], white, white,
			func() bool { return p.checkOn[i] }, nil)
	}
	radioText := [3][2]string{{"(o) Low", "( ) Low"}, {"(o) Mid", "( ) Mid"}, {"(o) High", "( ) High"}}
	for i := range p.radios {
		p.radios[i] = widget.NewToggle(listW, rowH, Small.Font, black, radioText[i][0], radioText[i][1], white, white,
			func() bool { return p.radioAt == i }, nil)
	}
	p.ring = widget.NewRing(ringDia, ringDia, &p.ringVal, 0, 1000,
		ringTheme, widget.WithStartAngle(dialStart), widget.WithThickness(ringThick))
	p.bar = widget.NewGauge(barW, barH, &p.barPct, 0, 100, black, color.RGBA{})
	p.pct = widget.NewLabel(60, 13, Size10.Font, func() string { return barText[p.shown] }, black)
	p.chart = widget.NewScope(chartW, chartH, scopeTheme)
	p.chart.Samples = chartSamples[:]
	p.chart.Lo, p.chart.Hi = 0, 100
	p.chart.DivX, p.chart.DivY = 1, 1 // no grid: the axes are drawn here
}

// ringTheme and scopeTheme are the plate's look on the black and white glass.
// The ring's fill is black (Accent) on a white track (Dim); its BG is left
// zero, which tinygui reads as "not painted, the edges hard", as the demo
// drew it before (a painted BG smooths the edges into it). The scope's trace
// and trigger marks are black (Ok, Accent), its grid and axes white (Dim,
// Border), on a white BG.
var (
	ringTheme  = &ui.Theme{Font: Size10.Font, FG: black, Accent: black, Dim: white}
	scopeTheme = &ui.Theme{Font: Size10.Font, FG: black, BG: white, Border: white, Accent: black, Dim: white, Ok: black}
)

// reset puts the bar back at 0 %.
func (p *plate) reset() { p.steps = 0 }

// Done reports that the bar is full: no more steps.
func (p *plate) done() bool { return p.steps >= widgetSteps }

// StepWidgets takes one bar step; Row then draws it and OldRow the step
// before. It allocates nothing.
func (r *Renderer) StepWidgets() {
	if !r.plate.done() {
		r.plate.steps++
	}
	r.y0 = -1
}

// at draws widget w, wd×ht, with its top left at (x, y).
func (r *Renderer) at(w ui.Widget, wd, ht uint16, x, y int16) {
	r.ctx = ui.NewContext(r.band, wd, ht, x, y)
	w.Draw(&r.ctx)
}

func (r *Renderer) rect(x, y, w, h int, c color.RGBA) {
	_ = r.band.FillRectangle(int16(x), int16(y), int16(w), int16(h), c)
}

// drawWidgets draws scene 4: the furniture and the plate.
func (r *Renderer) drawWidgets() {
	p := &r.plate
	p.shown = p.steps
	if r.old && p.shown > 0 {
		p.shown--
	}
	p.barPct = barSteps[p.shown]
	r.drawFurniture("Widgets", SceneWidgets, footerWord)

	for i, l := range p.list {
		y := listY + i*listPitch
		if i == listSel {
			r.rect(listX, y, listW, listH, black)
			l.SetColor(white)
		} else {
			l.SetColor(black)
		}
		r.at(l, listW-8, 14, listX+4, int16(y+1))
	}
	for i, t := range p.checks {
		r.at(t, listW, rowH, listX, int16(checkY0+i*checkDy))
	}
	for i, t := range p.radios {
		r.at(t, listW, rowH, listX, int16(radioY0+i*radioDy))
	}

	r.at(p.ring, ringDia, ringDia, gaugeX-ringDia/2, gaugeY-ringDia/2)
	for _, d := range tickDir {
		for t := tickR0; t <= tickR1; t++ {
			r.rect(gaugeX+(int(d[0])*t+128)>>8-1, gaugeY+(int(d[1])*t+128)>>8-1, 2, 2, black)
		}
	}
	needle := tickDir[dialPct/10]
	for t := 0; t <= needleLen; t++ {
		r.rect(gaugeX+(int(needle[0])*t+128)>>8-1, gaugeY+(int(needle[1])*t+128)>>8-1, 3, 3, black)
	}
	r.rect(gaugeX-4, gaugeY-4, 8, 8, black)

	r.at(p.pct, 60, 13, pctX, pctY)
	r.rect(barX, barY, barW, 1, black)
	r.rect(barX, barY+barH-1, barW, 1, black)
	r.rect(barX, barY, 1, barH, black)
	r.rect(barX+barW-1, barY, 1, barH, black)
	r.at(p.bar, barW, barH, barX, barY)

	r.rect(chartAxisX, chartTop-2, 1, chartAxisY-chartTop+3, black)
	r.rect(chartAxisX, chartAxisY, chartX+chartW-chartAxisX, 1, black)
	r.at(p.chart, chartW, chartH, chartX, chartTop)
}
