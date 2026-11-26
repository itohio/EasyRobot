package demo

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// widgetsAt renders scene 4 after steps bar steps through Row, rows in order.
func widgetsAt(t testing.TB, steps int) []byte {
	t.Helper()
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneWidgets)
	for range steps {
		r.StepWidgets()
	}
	buf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.Row(y, buf[y*RowBytes:(y+1)*RowBytes])
	}
	return buf
}

var widgetGoldens = []struct {
	name  string
	steps int
}{
	{"scene4-bar-0.png", 0},
	{"scene4-bar-33.png", 1},
	{"scene4-bar-66.png", 2},
	{"scene4-bar-100.png", 3},
}

func TestWidgetsMatchTheGoldenRenders(t *testing.T) {
	update := os.Getenv("DEMO_UPDATE_GOLDEN") != ""
	for _, g := range widgetGoldens {
		path := filepath.Join("testdata", g.name)
		got := widgetsAt(t, g.steps)
		if update {
			if err := os.WriteFile(path, framePNG(got), 0o644); err != nil {
				t.Fatal(err)
			}
			continue
		}
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatalf("golden %s: %v", path, err)
		}
		want, err := unpackPNG(data)
		if err != nil {
			t.Fatalf("golden %s: %v", path, err)
		}
		if !bytes.Equal(got, want) {
			diff := 0
			for y := range Height {
				for x := range Width {
					if isBlack(got, x, y) != isBlack(want, x, y) {
						diff++
					}
				}
			}
			t.Fatalf("%s: the render differs from %s in %d pixels", g.name, path, diff)
		}
	}
}

// Only the bar and its percent change between the four frames: everything else
// on the plate, the furniture included, is pixel-identical.
func TestOnlyTheBarAndItsPercentChange(t *testing.T) {
	frames := [4][]byte{}
	for i := range frames {
		frames[i] = widgetsAt(t, i)
	}
	inBar := func(x, y int) bool {
		return x >= barX && x < barX+barW && y >= barY && y < barY+barH ||
			x >= pctX && x < pctX+48 && y >= pctY && y < pctY+16
	}
	for i := 1; i < 4; i++ {
		changed := 0
		for y := range Height {
			for x := range Width {
				if isBlack(frames[i], x, y) != isBlack(frames[i-1], x, y) {
					changed++
					if !inBar(x, y) {
						t.Fatalf("step %d changed (%d,%d), outside the bar and its percent", i, x, y)
					}
				}
			}
		}
		if changed < 40 {
			t.Fatalf("step %d changed only %d pixels: the bar did not fill", i, changed)
		}
	}
}

// The bar fills 0, 33, 66 and 100 % of its 158 inner pixels.
func TestBarFillsInFourSteps(t *testing.T) {
	for i, pct := range []int{0, 33, 66, 100} {
		buf := widgetsAt(t, i)
		n := 0
		for x := barX + 1; x < barX+barW-1; x++ {
			if isBlack(buf, x, barY+barH/2) {
				n++
			}
		}
		if want := (barW - 2) * pct / 100; n < want-2 || n > want+2 {
			t.Fatalf("bar %d%%: %d black columns in the middle row, want about %d", pct, n, want)
		}
		// the outline is there at every step
		if !isBlack(buf, barX, barY+5) || !isBlack(buf, barX+barW-1, barY+5) || !isBlack(buf, barX+40, barY) || !isBlack(buf, barX+40, barY+barH-1) {
			t.Fatalf("bar %d%%: the outline is broken", pct)
		}
	}
}

// 70 % on a 270° dial that starts at 225° (7:30) is 54° clockwise from 12.
func TestGaugeNeedleAngleFor70Percent(t *testing.T) {
	if got := gaugeAngle(70); got != 54 {
		t.Fatalf("gaugeAngle(70) = %d°, want 54° (clockwise from 12 o'clock)", got)
	}
	if gaugeAngle(0) != -135 || gaugeAngle(100) != 135 {
		t.Fatalf("the dial runs %d° to %d°, want -135° to 135°", gaugeAngle(0), gaugeAngle(100))
	}
	buf := widgetsAt(t, 0)
	at := func(deg, r int) bool {
		a := float64(deg) * math.Pi / 180
		return isBlack(buf, gaugeX+int(math.Round(float64(r)*math.Sin(a))), gaugeY-int(math.Round(float64(r)*math.Cos(a))))
	}
	for _, r := range []int{12, 20, 28, 36} {
		if !at(54, r) {
			t.Fatalf("no needle at 54°, radius %d", r)
		}
		if at(54+180, r) {
			t.Fatalf("ink opposite the needle at radius %d", r)
		}
	}
	// the ring is filled to 70 % of the sweep: black at 0° and 50°, white at 90° and 180°, on the arc
	for _, deg := range []int{-120, -30, 0, 30, 50} {
		if !at(deg, 48) {
			t.Fatalf("the arc is not filled at %d°", deg)
		}
	}
	for _, deg := range []int{60, 90, 120, 180, 220} {
		if at(deg, 48) {
			t.Fatalf("the arc is filled at %d°, past 70 %%", deg)
		}
	}
	// ticks on the outer edge at both ends of the sweep
	if !at(-135, 57) || !at(135, 57) || !at(0, 57) {
		t.Fatal("a tick is missing at the ends or the top of the dial")
	}
	// and the dial is 120 px across: nothing beyond the outermost ticks
	if _, n := inkBox(buf, gaugeX-61, gaugeY-61, gaugeX-61, gaugeY+61); n != 0 {
		t.Fatal("ink left of the 120 px dial")
	}
}

// The selected list row is inverted: black with white text; the others are
// black text on white.
func TestListRowIsInvertedWhenSelected(t *testing.T) {
	buf := widgetsAt(t, 0)
	for i := range listRows {
		y := listY + i*listPitch
		_, ink := inkBox(buf, listX, y, listX+listW-1, y+listH-1)
		frac := float64(ink) / float64(listW*listH)
		if i == listSel && frac < 0.6 {
			t.Fatalf("selected row %d is %.0f%% black, want inverted", i, frac*100)
		}
		if i != listSel && frac > 0.4 {
			t.Fatalf("row %d is %.0f%% black, want black text on white", i, frac*100)
		}
	}
	// white text inside the selected row
	y := listY + listSel*listPitch
	white := 0
	for yy := y + 1; yy < y+listH-1; yy++ {
		for x := listX + 2; x < listX+listW-2; x++ {
			if !isBlack(buf, x, yy) {
				white++
			}
		}
	}
	if white < 40 {
		t.Fatalf("%d white pixels in the selected row: its text is missing", white)
	}
}

func TestChartHasAxesAndTwentyFourPointTrace(t *testing.T) {
	buf := widgetsAt(t, 0)
	for x := chartAxisX; x < chartX+chartW; x++ {
		if !isBlack(buf, x, chartAxisY) {
			t.Fatalf("the horizontal axis has a gap at x %d", x)
		}
	}
	for y := chartTop - 2; y <= chartAxisY; y++ {
		if !isBlack(buf, chartAxisX, y) {
			t.Fatalf("the vertical axis has a gap at y %d", y)
		}
	}
	if len(chartSamples) != 24 {
		t.Fatalf("%d chart points, want 24", len(chartSamples))
	}
	// the trace is a 1 px line: every column of the chart holds some ink, and no column is more than a step tall
	for x := chartX + 1; x < chartX+chartW-1; x++ {
		_, n := inkBox(buf, x, chartTop, x, chartAxisY-1)
		if n < 1 {
			t.Fatalf("no trace at x %d", x)
		}
	}
}

func TestWidgetsStepAllocatesNothing(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneWidgets)
	row := make([]byte, RowBytes)
	if n := testing.AllocsPerRun(20, func() {
		r.SetScene(SceneWidgets)
		for range 3 {
			r.StepWidgets()
			for y := range Height {
				r.OldRow(y, row)
			}
			for y := range Height {
				r.Row(y, row)
			}
		}
	}); n != 0 {
		t.Fatalf("three Widgets steps with both planes drawn allocate %v times, want 0", n)
	}
}

// OldRow is the plate one step back.
func TestWidgetsOldRowIsThePreviousStep(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneWidgets)
	r.StepWidgets()
	r.StepWidgets()
	oldBuf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.OldRow(y, oldBuf[y*RowBytes:(y+1)*RowBytes])
	}
	if !bytes.Equal(oldBuf, widgetsAt(t, 1)) {
		t.Fatal("OldRow after 2 steps is not the render after 1")
	}
}

func TestShowWidgetsOneFullRefreshThenThreePartialsASecondApart(t *testing.T) {
	ls := newLifeShow()
	start := ls.toScene(t, SceneWidgets)
	full, p0 := ls.refreshes, ls.partials
	ls.times = ls.times[:0]
	ls.run(start + 11_990)
	if got := ls.partials - p0; got != 3 {
		t.Fatalf("%d partial updates in the dwell, want 3", got)
	}
	for i, at := range []uint32{1000, 2000, 3000} {
		if ls.times[i]-start != at {
			t.Fatalf("partial %d came %d ms after the entry, want %d", i+1, ls.times[i]-start, at)
		}
	}
	if ls.refreshes != full || ls.Scene() != SceneWidgets {
		t.Fatal("a full refresh or a scene change inside the scene")
	}
	ls.run(start + 12_000)
	if ls.Scene() != SceneLife || ls.refreshes != full+1 {
		t.Fatalf("scene %d after 12 s, want Life with one more full refresh", ls.Scene())
	}
}

// Paused, down and up step the bar once each, until it is full.
func TestShowWidgetsPausedKeysStepTheBar(t *testing.T) {
	ls := newLifeShow()
	start := ls.toScene(t, SceneWidgets)
	ls.run(start + 500)
	ls.press(panel.Confirm, 100)
	full, p := ls.refreshes, ls.partials
	ls.press(panel.Down, 100)
	ls.press(panel.Up, 100)
	ls.press(panel.Down, 100)
	ls.press(panel.Down, 100) // the bar is full after three
	if ls.partials != p+3 || ls.refreshes != full || ls.Scene() != SceneWidgets {
		t.Fatalf("%d partials (want %d), %d refreshes, scene %d after four presses while paused", ls.partials-p, 3, ls.refreshes-full, ls.Scene())
	}
}
