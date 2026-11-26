package demo

import "testing"

// The pause mark's two bars: 4×10 black rectangles at x 160 and x 168, y 288 to
// 297, on a white footer: nothing else within 4 px of them is black.
// The golden pins the whole frame; this pins the two bars on their own, so a
// bar that moves a pixel, or changes size, fails here by name.
const (
	barY0, barY1 = 288, 298 // rows 288–297
	barNear      = 4        // pixels of the footer checked around each bar
)

func TestPauseMarkIsTwoBarsFourByTenAtX160AndX168(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetView(View{Scene: SceneTitle, Paused: true})
	var row [RowBytes]byte
	black := func(x int) bool { return row[x/8]&(0x80>>(x%8)) == 0 }
	for y := barY0 - barNear; y < barY1+barNear; y++ {
		r.Row(y, row[:])
		for x := 160 - barNear; x < 172+barNear; x++ {
			inBar := y >= barY0 && y < barY1 && (x >= 160 && x < 164 || x >= 168 && x < 172)
			if black(x) != inBar {
				t.Fatalf("pixel (%d, %d) of the pause mark is black=%v, want %v: the bars are 4×10 at x 160 and x 168, y 288", x, y, black(x), inBar)
			}
		}
	}
}
