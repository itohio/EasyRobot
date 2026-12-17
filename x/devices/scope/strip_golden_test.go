package scope_test

import (
	"crypto/sha256"
	"fmt"
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/scope"
	"github.com/itohio/EasyRobot/x/devices/ssd1306"
	"github.com/itohio/EasyRobot/x/devices/ssd1306/ssd1306test"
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

// plotters draw a trace into a rectangle: scope.Plot, and tinygui's draw.Plot, which is the same drawing.
var plotters = map[string]func(c fb.Canvas, r scope.Rect, trace []int16, g int){
	"scope.Plot": func(c fb.Canvas, r scope.Rect, trace []int16, g int) { scope.Plot(canvasFrame{c}, r, trace, g) },
	"draw.Plot": func(c fb.Canvas, r scope.Rect, trace []int16, g int) {
		draw.Plot(c, fb.Lit, draw.Rect{X: r.X, Y: r.Y, W: r.W, H: r.H}, trace, g)
	},
}

// paint draws what plot does on a dark screen of an unbuffered display, and returns the panel: its RAM is what the golden hashes
// (as the old driver's 1025-byte transfer).
func paint(plot func(fb.Canvas), buffered bool) *ssd1306test.Panel {
	p := &ssd1306test.Panel{}
	var d *ssd1306.Device
	if buffered {
		var err error
		if d, err = ssd1306.NewWithBuffer(p, ssd1306.Address, fb.NewMono(ssd1306.Width, ssd1306.Height, fb.Pages)); err != nil {
			panic(err)
		}
	} else {
		d = ssd1306.New(p, ssd1306.Address)
	}
	if err := d.Paint(func(c fb.Canvas) { c.Fill(0, 0, ssd1306.Width, ssd1306.Height, fb.Dark); plot(c) }); err != nil {
		panic(err)
	}
	return p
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

// the signals the strip is pinned on.
func stripSignals() map[string]func(int) int16 {
	return map[string]func(int) int16{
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
}

// The strip as the i2slpf firmware draws it (without the header): the frames of a ring fed 4096 frames of each signal, through Copy, Trigger,
// the peak, Gain and Plot, flushed to an ssd1306.Device, as SHA-256 of the 1025-byte transfer. The hashes were taken from the firmware's own
// code and the i2slpf ring, trigger and gain it had before they were deleted (ER-WAVE-3): the picture is pixel for pixel the same.
var stripGolden = map[string]string{
	"clipped (beyond range)": "92ee7c4c7284b883ee84ebc36620f90f09b66fe67de95b09915ecef5f03429c9",
	"full scale sine":        "a8f52fe44cbd18c347002ba0ad4671667a13ff34161ffc89af4b7287fc29863a",
	"full scale square":      "86bdb0c4e977238895dcec6d94825b80b2c7975c427eaec1238dd3d168faa36b",
	"half scale sine":        "c78c815910b3b86c422a2bb3bdd9b0226bcbcc8851ab1892e44bb5359ff94fa0",
	"impulses":               "b3c7a394ca01b5f99e056f97f7fea7df5218ecb28dff1ebdd0128cb0fe6995cb",
	"quiet sine, big gain":   "fe82001adf5c481befb0e98e348ad298432dfa7954a14b16d31db59ec3407720",
	"silence":                "1a5ff87279a2041466c14a66c0641fcb864285a4a5188ac1d9b29042fffe60aa",
	"single steep edge":      "6af72bc19ecd56ce29e0781f73771b5d1bbdd4cd39ff7cf420ca0f5009d8b4d2",
	"slow ramp":              "d7481c5d1b61f2adc1bda2b29e5cfda49624a25367a5a9a2c5bce2b685b33c2e",
}

// the strip the way drivers/i2slpf's draw composes it: the trace is 128 samples (the panel's width), in rows 14..63.
func strip(sig func(int) int16, plot func(fb.Canvas, scope.Rect, []int16, int), buffered bool) [sha256.Size]byte {
	var ring scope.Ring
	for first := 0; first < 4096; first += 64 {
		ring.Feed(fill(func(f int) int16 { return sig(first + f) }, 64))
	}
	var snap [scope.Snapshot]int16
	if have := ring.Copy(&snap); have != scope.Snapshot {
		panic("the ring is not full")
	}
	start, _ := scope.Trigger(snap[:], ssd1306.Width)
	trace := snap[start : start+ssd1306.Width]
	peak := 0
	for _, v := range trace {
		peak = max(peak, int(v), -int(v))
	}
	g := scope.Gain(peak)
	p := paint(func(c fb.Canvas) { plot(c, scope.Rect{X: 0, Y: 14, W: ssd1306.Width, H: 50}, trace, g) }, buffered)
	return sha256.Sum256(p.Transfer())
}

func TestStripIsPixelForPixelWhatTheFirmwareDrew(t *testing.T) {
	signals := stripSignals()
	if len(signals) != len(stripGolden) {
		t.Fatalf("%d signals, %d golden frames", len(signals), len(stripGolden))
	}
	for name, sig := range signals {
		want, ok := stripGolden[name]
		if !ok {
			t.Fatalf("%s: no golden frame", name)
		}
		for pname, plot := range plotters {
			for _, buffered := range []bool{false, true} {
				if got := fmt.Sprintf("%x", strip(sig, plot, buffered)); got != want {
					t.Fatalf("%s by %s (buffered %v): the strip's frame is %s, the firmware's was %s", name, pname, buffered, got, want)
				}
			}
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
	a := paint(func(c fb.Canvas) { scope.Plot(canvasFrame{c}, scope.Rect{X: 0, Y: 10, W: 40, H: 30}, trace, 1) }, false)
	b := paint(func(c fb.Canvas) { scope.Plot(canvasFrame{c}, scope.Rect{X: 30, Y: 20, W: 40, H: 30}, trace, 1) }, false)
	for x := 0; x < 40; x++ {
		for y := 10; y < 40; y++ {
			if a.Lit(x, y) != b.Lit(x+30, y+10) {
				t.Fatalf("pixel (%d,%d) differs from its shifted twin", x, y)
			}
		}
	}
	empty := paint(func(c fb.Canvas) {
		scope.Plot(canvasFrame{c}, scope.Rect{X: 0, Y: 0, W: 0, H: 30}, trace, 1)
		scope.Plot(canvasFrame{c}, scope.Rect{X: 0, Y: 0, W: 40, H: 30}, nil, 1)
	}, false)
	for _, v := range empty.RAM {
		if v != 0 {
			t.Fatal("an empty rectangle or trace drew something")
		}
	}
}

// the drawing takes no memory of its own.
func TestPlotDoesNotAllocate(t *testing.T) {
	trace := make([]int16, 128)
	for i := range trace {
		trace[i] = int16(i * 200)
	}
	var f scope.Frame = canvasFrame{fb.NewMono(ssd1306.Width, ssd1306.Height, fb.Pages)} // boxed once: the call is what is counted
	if n := testing.AllocsPerRun(100, func() { scope.Plot(f, scope.Rect{Y: 14, W: 128, H: 50}, trace, 2) }); n != 0 {
		t.Fatalf("%v allocations a call", n)
	}
}
