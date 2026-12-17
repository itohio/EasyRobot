package ssd1306

import (
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/itohio/EasyRobot/x/devices/ssd1306/ssd1306test"
)

// pen is what a picture draws with: one pixel set or cleared, off-panel pixels ignored by the device.
type pen func(x, y int, on bool)

// picture draws on a dark screen.
type picture struct {
	name string
	draw func(set pen)
}

func hline(set pen, x0, x1, y int) {
	for x := x0; x <= x1; x++ {
		set(x, y, true)
	}
}

func vline(set pen, x, y0, y1 int) {
	for y := y0; y <= y1; y++ {
		set(x, y, true)
	}
}

func circle(set pen, cx, cy, r int) {
	x, y, e := r, 0, 1-r
	for x >= y {
		for _, p := range [8][2]int{{x, y}, {y, x}, {-y, x}, {-x, y}, {-x, -y}, {-y, -x}, {y, -x}, {x, -y}} {
			set(cx+p[0], cy+p[1], true)
		}
		y++
		if e < 0 {
			e += 2*y + 1
		} else {
			x--
			e += 2*(y-x) + 1
		}
	}
}

func noise(set pen, seed uint64, percent int) {
	r := rand.New(rand.NewPCG(seed, 1))
	for y := 0; y < 64; y++ {
		for x := 0; x < 128; x++ {
			if r.IntN(100) < percent {
				set(x, y, true)
			}
		}
	}
}

// the 20 pictures: panel edges and page seams, off-panel pixels, set-then-clear, lines, circles, dither, noise and a scope trace.
var pictures = [...]picture{
	{"blank", func(set pen) {}},
	{"all lit", func(set pen) {
		for y := 0; y < 64; y++ {
			hline(set, 0, 127, y)
		}
	}},
	{"corners", func(set pen) {
		for _, p := range [4][2]int{{0, 0}, {127, 0}, {0, 63}, {127, 63}} {
			set(p[0], p[1], true)
		}
	}},
	{"off panel ignored", func(set pen) {
		for _, p := range [][2]int{{-1, 0}, {128, 0}, {0, -1}, {0, 64}, {1000, 1000}, {-1000, 5}, {5, 5}, {127, 63}, {128, 64}} {
			set(p[0], p[1], true)
		}
	}},
	{"page seams", func(set pen) {
		for _, y := range []int{7, 8, 15, 16, 31, 32, 55, 56, 63} {
			hline(set, 0, 127, y)
		}
	}},
	{"column lines", func(set pen) {
		for _, x := range []int{0, 63, 64, 127} {
			vline(set, x, 0, 63)
		}
	}},
	{"checkerboard", func(set pen) {
		for y := 0; y < 64; y++ {
			for x := 0; x < 128; x++ {
				if (x+y)%2 == 0 {
					set(x, y, true)
				}
			}
		}
	}},
	{"inverse checkerboard by clearing", func(set pen) {
		for y := 0; y < 64; y++ {
			hline(set, 0, 127, y)
		}
		for y := 0; y < 64; y++ {
			for x := 0; x < 128; x++ {
				if (x+y)%2 == 0 {
					set(x, y, false)
				}
			}
		}
	}},
	{"diagonal", func(set pen) {
		for y := 0; y < 64; y++ {
			set(2*y, y, true)
			set(2*y+1, y, true)
		}
	}},
	{"anti-diagonal", func(set pen) {
		for x := 0; x < 128; x++ {
			set(x, 63-x/2, true)
		}
	}},
	{"circle in the middle", func(set pen) { circle(set, 64, 32, 30) }},
	{"circle off the corner", func(set pen) { circle(set, 10, 10, 20) }},
	{"filled rectangle", func(set pen) {
		for y := 10; y <= 50; y++ {
			hline(set, 20, 100, y)
		}
	}},
	{"panel outline", func(set pen) {
		hline(set, 0, 127, 0)
		hline(set, 0, 127, 63)
		vline(set, 0, 0, 63)
		vline(set, 127, 0, 63)
	}},
	{"noise 25 percent", func(set pen) { noise(set, 1, 25) }},
	{"noise 50 percent", func(set pen) { noise(set, 2, 50) }},
	{"noise 90 percent then cleared 10", func(set pen) {
		noise(set, 3, 90)
		r := rand.New(rand.NewPCG(4, 1))
		for range 600 {
			set(r.IntN(128), r.IntN(64), false)
		}
	}},
	{"dither bars", func(set pen) {
		for y := 0; y < 64; y++ {
			for x := 0; x < 128; x++ {
				if (x%4)*16 < y {
					set(x, y, true)
				}
			}
		}
	}},
	{"scope trace", func(set pen) {
		for x := 0; x < 128; x += 4 {
			set(x, 38, true)
		}
		prev := 38
		for x := 0; x < 128; x++ {
			y := 38 - int(24*math.Sin(float64(x)/9))
			for yy := min(prev, y); yy <= max(prev, y); yy++ {
				set(x, yy, true)
			}
			prev = y
		}
	}},
	{"parabola", func(set pen) {
		for x := 0; x < 128; x++ {
			set(x, (x*x)/17%64, true)
		}
	}},
}

// the RAM the old driver left for each picture, 1024 bytes each in order, captured from the first version of this test
// (Clear, SetPixel and Flush) before the frame buffer was removed.
func expectedFrames(t *testing.T) [][]byte {
	t.Helper()
	b, err := os.ReadFile("testdata/pictures.bin")
	if err != nil {
		t.Fatal(err)
	}
	if len(b) != len(pictures)*ssd1306test.RAMSize {
		t.Fatalf("testdata/pictures.bin has %d bytes, want %d frames of %d", len(b), len(pictures), ssd1306test.RAMSize)
	}
	out := make([][]byte, len(pictures))
	for i := range out {
		out[i] = b[i*ssd1306test.RAMSize : (i+1)*ssd1306test.RAMSize]
	}
	return out
}

func diff(t *testing.T, name string, got, want []byte) {
	t.Helper()
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("%s: RAM byte %d (page %d, column %d) is %#02x, want %#02x", name, i, i/128, i%128, got[i], want[i])
		}
	}
}

// the old driver's picture: Clear, draw with SetPixel, Flush.
func oldFrame(t *testing.T, p picture) []byte {
	t.Helper()
	var panel ssd1306test.Panel
	d := New(&panel, Address)
	d.Clear()
	p.draw(d.SetPixel)
	if err := d.Flush(); err != nil {
		t.Fatal(err)
	}
	return panel.RAM[:]
}

func TestThePicturesAreWhatTheOldDriverLeftOnThePanel(t *testing.T) {
	if len(pictures) != 20 {
		t.Fatalf("%d pictures, want 20", len(pictures))
	}
	want := expectedFrames(t)
	for i, p := range pictures {
		diff(t, p.name, oldFrame(t, p), want[i])
	}
}

func TestThePicturesDiffer(t *testing.T) {
	want := expectedFrames(t)
	for i := range want {
		for j := i + 1; j < len(want); j++ {
			if string(want[i]) == string(want[j]) {
				t.Errorf("pictures %q and %q left the same RAM: the pair proves nothing", pictures[i].name, pictures[j].name)
			}
		}
	}
}
