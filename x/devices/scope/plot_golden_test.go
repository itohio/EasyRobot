package scope_test

import (
	"bytes"
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/i2slpf"
	"github.com/itohio/EasyRobot/x/devices/scope"
	"github.com/itohio/EasyRobot/x/devices/ssd1306"
)

// bus keeps the last transaction, which Flush makes the whole frame (a control byte and the 1024 bytes).
type bus struct{ last []byte }

func (b *bus) Tx(addr uint16, w, r []byte) error {
	if len(w) > 1000 {
		b.last = append(b.last[:0], w...)
	}
	return nil
}
func (b *bus) ReadRegister(addr uint8, reg uint8, buf []byte) error  { return nil }
func (b *bus) WriteRegister(addr uint8, reg uint8, buf []byte) error { return nil }

// Today's drawing of the trace, copied as it is from drivers/i2slpf/main.go (draw and y, with their constants), which this package replaces:
// the centre line, the trace, the join of the columns. The header is left out: it is not this package's yet.
const (
	traceTop    = 14
	traceBottom = 63
	traceMid    = (traceTop + traceBottom) / 2
	traceHalf   = (traceBottom - traceTop) / 2
)

func y(v, g int) int {
	r := traceMid - v*g*traceHalf/32768
	return min(max(r, traceTop), traceBottom)
}

func drawToday(d *ssd1306.Device, trace []int16, g int) {
	for x := 0; x < i2slpf.Width; x += 4 { // the centre line, dotted
		d.SetPixel(x, traceMid, true)
	}
	prev := y(int(trace[0]), g)
	for x, v := range trace {
		yy := y(int(v), g)
		for r := min(prev, yy); r <= max(prev, yy); r++ { // join this column to the last one, so a steep edge is a line
			d.SetPixel(x, r, true)
		}
		prev = yy
	}
}

// ring content the way the audio core writes it: blocks of 64 frames, the left words carrying the signal in the top 16 bits.
func fill(sig func(frame int) int16, frames int) []uint32 {
	tx := make([]uint32, 2*frames)
	for f := 0; f < frames; f++ {
		tx[2*f] = uint32(int32(sig(f))) << 16
	}
	return tx
}

func sine(amp, period float64) func(int) int16 {
	return func(f int) int16 { return int16(amp * math.Sin(2*math.Pi*float64(f)/period)) }
}

func TestPlotDrawsTheSamePixelsAsTheFirmwareDoes(t *testing.T) {
	signals := map[string]func(int) int16{
		"quiet sine, big gain":   sine(300, 160),
		"half scale sine":        sine(16000, 96),
		"full scale sine":        sine(32767, 200),
		"full scale square":      func(f int) int16 { return [2]int16{32767, -32768}[f/80%2] },
		"single steep edge":      func(f int) int16 { return [2]int16{-20000, 20000}[min(f/3000, 1)] },
		"impulses":               func(f int) int16 { return [2]int16{0, 30000}[btoi(f%97 == 0)] },
		"silence":                func(f int) int16 { return 0 },
		"clipped (beyond range)": sine(32767, 33),
		"slow ramp":              func(f int) int16 { return int16(f%2000*30 - 30000) },
	}
	for name, sig := range signals {
		var ours scope.Ring
		var today i2slpf.Scope
		for first := 0; first < 4096; first += 64 {
			blk := fill(func(f int) int16 { return sig(first + f) }, 64)
			ours.Feed(blk)
			today.Feed(blk)
		}
		var a, b [i2slpf.Snapshot]int16
		if have := today.Copy(&a); have != i2slpf.Snapshot {
			t.Fatalf("%s: the ring holds %d", name, have)
		}
		if scope.Snapshot != i2slpf.Snapshot || ours.Copy(&b) != scope.Snapshot || a != b {
			t.Fatalf("%s: the two rings differ", name)
		}
		start, _ := i2slpf.Trigger(a[:], i2slpf.Width)
		trace := a[start : start+i2slpf.Width]
		peak := 0
		for _, v := range trace {
			peak = max(peak, int(v), -int(v))
		}
		g := i2slpf.Gain(peak)

		bt, bp := &bus{}, &bus{}
		dt, dp := ssd1306.New(bt, ssd1306.Address), ssd1306.New(bp, ssd1306.Address)
		drawToday(dt, trace, g)
		scope.Plot(dp, scope.Rect{X: 0, Y: traceTop, W: i2slpf.Width, H: traceBottom - traceTop + 1}, trace, g)
		if err := dt.Flush(); err != nil {
			t.Fatal(err)
		}
		if err := dp.Flush(); err != nil {
			t.Fatal(err)
		}
		if !bytes.Equal(bt.last, bp.last) {
			t.Fatalf("%s (gain %d): the package draws other pixels than the firmware does", name, g)
		}
		set := 0
		for _, c := range bt.last[1:] {
			for ; c != 0; c &= c - 1 {
				set++
			}
		}
		if set < i2slpf.Width/4 { // the centre line at least: the comparison is not between two blank frames
			t.Fatalf("%s: only %d pixels set", name, set)
		}
	}
}

func btoi(b bool) int {
	if b {
		return 1
	}
	return 0
}

// the rectangle moves and clips the drawing: a trace in another place is the same picture shifted, an empty trace draws nothing.
func TestPlotInAnotherRectIsTheSamePictureShifted(t *testing.T) {
	trace := make([]int16, 40)
	for i := range trace {
		trace[i] = int16(i*1500 - 30000)
	}
	a, b := &bus{}, &bus{}
	da, db := ssd1306.New(a, ssd1306.Address), ssd1306.New(b, ssd1306.Address)
	scope.Plot(da, scope.Rect{X: 0, Y: 10, W: 40, H: 30}, trace, 1)
	scope.Plot(db, scope.Rect{X: 30, Y: 20, W: 40, H: 30}, trace, 1)
	for x := 0; x < 40; x++ {
		for y := 10; y < 40; y++ {
			if da.Pixel(x, y) != db.Pixel(x+30, y+10) {
				t.Fatalf("pixel (%d,%d) differs from its shifted twin", x, y)
			}
		}
	}
	scope.Plot(da, scope.Rect{X: 0, Y: 0, W: 0, H: 30}, trace, 1)
	scope.Plot(da, scope.Rect{X: 0, Y: 0, W: 40, H: 30}, nil, 1)
}

// the drawing takes no memory of its own.
func TestPlotDoesNotAllocate(t *testing.T) {
	trace := make([]int16, 128)
	for i := range trace {
		trace[i] = int16(i * 200)
	}
	d := ssd1306.New(&bus{}, ssd1306.Address)
	if n := testing.AllocsPerRun(100, func() { scope.Plot(d, scope.Rect{Y: 14, W: 128, H: 50}, trace, 2) }); n != 0 {
		t.Fatalf("%v allocations a call", n)
	}
}
