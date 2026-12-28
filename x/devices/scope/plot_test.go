package scope_test

import (
	"testing"

	"github.com/itohio/EasyRobot/x/devices/scope"
	"github.com/itohio/EasyRobot/x/devices/ssd1306"
	"github.com/itohio/tinygui/draw"
	"github.com/itohio/tinygui/fb"
)

// canvasFrame is scope.Frame over a tinygui canvas: a pixel set or cleared, off-panel pixels ignored.
type canvasFrame struct{ c fb.Canvas }

func (f canvasFrame) SetPixel(x, y int, on bool) {
	if uint(x) >= ssd1306.Width || uint(y) >= ssd1306.Height {
		return
	}
	if on {
		f.c.SetPixel(int16(x), int16(y), fb.Lit)
	} else {
		f.c.SetPixel(int16(x), int16(y), fb.Dark)
	}
}

// scope.Plot draws what tinygui's draw.Plot draws (the strip golden pins draw.Plot): the same panel RAM for traces of each shape, gains and rectangles,
// including rows beyond the rectangle, an empty trace and an empty rectangle.
func TestPlotIsTheSamePictureAsDrawPlot(t *testing.T) {
	ramp := make([]int16, 128)
	for i := range ramp {
		ramp[i] = int16(i*500 - 32000)
	}
	square := make([]int16, 128)
	for i := range square {
		square[i] = 30000
		if i/8%2 == 1 {
			square[i] = -30000
		}
	}
	for _, tc := range []struct {
		name  string
		r     scope.Rect
		trace []int16
		g     int
	}{
		{"ramp", scope.Rect{Y: 14, W: 128, H: 50}, ramp, 1},
		{"square at gain 2 clamps to the rectangle", scope.Rect{Y: 14, W: 128, H: 50}, square, 2},
		{"shifted rectangle", scope.Rect{X: 30, Y: 20, W: 40, H: 30}, ramp, 1},
		{"trace longer than the rectangle", scope.Rect{X: 5, Y: 0, W: 20, H: 64}, ramp, 1},
		{"empty trace", scope.Rect{W: 40, H: 30}, nil, 1},
		{"empty rectangle", scope.Rect{W: 0, H: 30}, ramp, 1},
	} {
		a := paint(func(c fb.Canvas) { scope.Plot(canvasFrame{c}, tc.r, tc.trace, tc.g) }, false)
		b := paint(func(c fb.Canvas) {
			draw.Plot(c, fb.Lit, draw.Rect{X: tc.r.X, Y: tc.r.Y, W: tc.r.W, H: tc.r.H}, tc.trace, tc.g)
		}, false)
		if string(a.Transfer()) != string(b.Transfer()) {
			t.Fatalf("%s: scope.Plot and draw.Plot draw different pictures", tc.name)
		}
	}
}

func TestScopePlotDoesNotAllocate(t *testing.T) {
	trace := make([]int16, 128)
	for i := range trace {
		trace[i] = int16(i * 200)
	}
	var f scope.Frame = canvasFrame{fb.NewMono(ssd1306.Width, ssd1306.Height, fb.Pages)} // boxed once: the call is what is counted
	if n := testing.AllocsPerRun(100, func() { scope.Plot(f, scope.Rect{Y: 14, W: 128, H: 50}, trace, 2) }); n != 0 {
		t.Fatalf("%v allocations a call", n)
	}
}
