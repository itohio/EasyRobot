package scope

// Frame is what the drawing needs of a monochrome panel: one pixel set or cleared, off-panel pixels ignored. ssd1306.Device has it.
type Frame interface {
	SetPixel(x, y int, on bool)
}

// Rect is a rectangle of the panel in pixels: X, Y its top-left pixel, W, H its size.
type Rect struct{ X, Y, W, H int }

// Plot draws trace into r of f, on the display core: one sample a column, from r.X, at most r.W columns. A sample v (16 bits, positive up)
// at gain g is v*g/32768 of the way from the centre row to the top or bottom row of r, so a trace of gain Gain(peak) just fits; rows beyond
// r are clamped to its first and last. A dotted centre line (every fourth column) is drawn first, and each column is joined to the previous
// by a vertical line, so a steep edge shows as a line. It uses no memory of its own and draws nothing for an empty trace or rectangle.
func Plot(f Frame, r Rect, trace []int16, g int) {
	n := min(len(trace), r.W)
	if n <= 0 || r.H <= 0 {
		return
	}
	top, bottom := r.Y, r.Y+r.H-1
	mid, half := (top+bottom)/2, (bottom-top)/2
	row := func(v int) int {
		return min(max(mid-v*g*half/32768, top), bottom)
	}
	for x := 0; x < n; x += 4 {
		f.SetPixel(r.X+x, mid, true)
	}
	prev := row(int(trace[0]))
	for x, v := range trace[:n] {
		yy := row(int(v))
		for y := min(prev, yy); y <= max(prev, yy); y++ {
			f.SetPixel(r.X+x, y, true)
		}
		prev = yy
	}
}
