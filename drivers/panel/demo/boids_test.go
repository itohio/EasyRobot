package demo

import (
	"bytes"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// boidsAt renders the flock after steps steps through Row, rows in order.
func boidsAt(t testing.TB, steps int) []byte {
	t.Helper()
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneBoids)
	for range steps {
		r.StepBoids()
	}
	buf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.Row(y, buf[y*RowBytes:(y+1)*RowBytes])
	}
	return buf
}

var boidsGoldens = []struct {
	name  string
	steps int
}{
	{"scene6-0.png", 0},
	{"scene6-10.png", 10},
}

// The flock's goldens, byte for byte; remake with DEMO_UPDATE_GOLDEN=1 after
// looking at the PNGs.
func TestBoidsMatchTheGoldenRenders(t *testing.T) {
	update := os.Getenv("DEMO_UPDATE_GOLDEN") != ""
	for _, g := range boidsGoldens {
		path := filepath.Join("testdata", g.name)
		got := boidsAt(t, g.steps)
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

// wrapDist is the distance in px between two boids on the torus.
func wrapDist(a, b boid) float64 {
	dx := math.Abs(float64(a.x - b.x))
	dy := math.Abs(float64(a.y - b.y))
	dx = math.Min(dx, boidW-dx)
	dy = math.Min(dy, boidH-dy)
	return math.Hypot(dx, dy) / boidFix
}

func minDist(b *Boids) float64 {
	m := math.Inf(1)
	f := b.frame(0)
	for i := range b.n {
		for j := i + 1; j < b.n; j++ {
			m = math.Min(m, wrapDist(f[i], f[j]))
		}
	}
	return m
}

func TestBoidsKeepApart(t *testing.T) {
	var b Boids
	b.Reset()
	if b.n != BoidCount {
		t.Fatalf("%d boids, want %d", b.n, BoidCount)
	}
	if d := minDist(&b); d < BoidMinDist {
		t.Fatalf("seed has two boids %.1f px apart (the first 600 steps, 20 dwells), want at least %d", d, BoidMinDist)
	}
	for s := 1; s <= 600; s++ {
		b.Step()
		if d := minDist(&b); d < BoidMinDist {
			t.Fatalf("step %d: two boids %.1f px apart (the first 600 steps, 20 dwells), want at least %d", s, d, BoidMinDist)
		}
	}
}

// Each boid moves about 12 px a step: between 10 and 14.5 over the first 50.
func TestBoidsMoveAboutTwelvePixelsAStep(t *testing.T) {
	var b Boids
	b.Reset()
	for s := 0; s < 50; s++ {
		b.Step()
		for i := range b.n {
			v := math.Hypot(float64(b.frame(0)[i].vx), float64(b.frame(0)[i].vy)) / boidFix
			if v < 10 || v > 14.5 {
				t.Fatalf("step %d boid %d speed %.1f px, want about 12", s, i, v)
			}
		}
	}
}

func TestBoidsAreDeterministicAndFlockMoves(t *testing.T) {
	var a, b Boids
	a.Reset()
	b.Reset()
	for range 20 {
		a.Step()
		b.Step()
	}
	if *a.frame(0) != *b.frame(0) {
		t.Fatal("the same seed gives different flocks")
	}
	var c Boids
	c.Reset()
	if *a.frame(0) == *c.frame(0) {
		t.Fatal("twenty steps did not move the flock")
	}
}

// lone sets up one boid and nothing else.
func lone(b *Boids, x, y, vx, vy int32) {
	b.Reset()
	b.n = 1
	for k := range 4 {
		b.frame(k)[0] = boid{x - vx*int32(k), y - vy*int32(k), vx, vy}
	}
}

func TestBoidLeavingTheRightEdgeComesBackAtTheLeft(t *testing.T) {
	var b Boids
	lone(&b, 396*boidFix, 100*boidFix, 12*boidFix, 0)
	b.Step()
	if got := b.frame(0)[0].x; got != 8*boidFix {
		t.Fatalf("boid at x 396 moving 12 px is at x %d/16 px, want 8 px (wrapped)", got)
	}
	lone(&b, 3*boidFix, 100*boidFix, -12*boidFix, 0)
	b.Step()
	if got := b.frame(0)[0].x; got != 391*boidFix {
		t.Fatalf("boid at x 3 moving left is at %d/16 px, want 391 px", got)
	}
	lone(&b, 100*boidFix, 250*boidFix, 0, 12*boidFix)
	b.Step()
	if got := b.frame(0)[0].y; got != 10*boidFix {
		t.Fatalf("boid leaving the bottom is at y %d/16 px of the field, want 10 px", got)
	}
}

// renderLone draws one boid on a clear field, with the trail history it has.
func renderLone(vx, vy int32) (buf []byte, x, y int32) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneBoids)
	x, y = 200*boidFix, 120*boidFix
	lone(&r.boids, x, y, vx, vy)
	buf = make([]byte, RowBytes*Height)
	for yy := range Height {
		r.Row(yy, buf[yy*RowBytes:(yy+1)*RowBytes])
	}
	return buf, x, y
}

// The triangle points along the velocity: the ink farthest from the ink's
// centre, which is the head's dot, lies within half an octant of it. Checked
// in 16 directions, 12 px a step.
func TestBoidTriangleHeadsAlongTheVelocity(t *testing.T) {
	for k := range 16 {
		a := float64(k) * math.Pi / 8
		vx, vy := int32(math.Round(12*boidFix*math.Cos(a))), int32(math.Round(12*boidFix*math.Sin(a)))
		buf, x, y := renderLone(vx, vy)
		var sx, sy, n float64
		// the trail dots are 12 px behind: look only within 7 px: the diagonal trail is 8.5 px off of the boid
		cx, cy := int(x/boidFix), int(y/boidFix)+30
		for py := cy - 7; py <= cy+7; py++ {
			for px := cx - 7; px <= cx+7; px++ {
				if isBlack(buf, px, py) {
					sx, sy, n = sx+float64(px), sy+float64(py), n+1
				}
			}
		}
		if n < 25 {
			t.Fatalf("direction %d: only %v ink pixels around the boid", k, n)
		}
		mx, my := sx/n, sy/n
		best, bx, by := -1.0, 0.0, 0.0
		for py := cy - 7; py <= cy+7; py++ {
			for px := cx - 7; px <= cx+7; px++ {
				if isBlack(buf, px, py) {
					if d := math.Hypot(float64(px)-mx, float64(py)-my); d > best {
						best, bx, by = d, float64(px)-mx, float64(py)-my
					}
				}
			}
		}
		got := math.Atan2(by, bx)
		diff := math.Abs(math.Remainder(got-a, 2*math.Pi))
		if diff > math.Pi/8 {
			t.Fatalf("direction %d (%.0f°): the head points %.0f°", k, a*180/math.Pi, got*180/math.Pi)
		}
	}
}

// The triangle is a filled shape about 9 px long, and the trail is one black
// pixel at each of the two earlier positions.
func TestBoidTriangleIsFilledAndTrailsAreOnePixel(t *testing.T) {
	buf, x, y := renderLone(12*boidFix, 0)
	cx, cy := int(x/boidFix), int(y/boidFix)+30
	box, n := inkBox(buf, cx-8, cy-8, cx+11, cy+8)
	if n < 30 || n > 55 {
		t.Fatalf("%d ink pixels in triangle and dot, want a filled shape of about 40", n)
	}
	if w := box.x1 - box.x0 + 1; w < 9 || w > 12 {
		t.Fatalf("triangle and dot are %d px long, want 9 px and the 2 px dot", w)
	}
	if h := box.y1 - box.y0 + 1; h < 6 || h > 8 {
		t.Fatalf("triangle is %d px wide, want about 7", h)
	}
	for k := 1; k <= 2; k++ {
		px := cx - 12*k
		if !isBlack(buf, px, cy) {
			t.Fatalf("no trail dot %d steps back at x %d", k, px)
		}
		if _, n := inkBox(buf, px-3, cy-3, px+3, cy+3); n != 1 {
			t.Fatalf("trail %d is %d ink pixels, want 1", k, n)
		}
	}
	if _, all := inkBox(buf, 0, 30, 399, 281); all != n+2 {
		t.Fatalf("%d ink pixels in the field, want the boid's %d and the two trail dots", all, n)
	}
}

func TestBoidsFlockDrawsFourteenAndLeavesTheFurniture(t *testing.T) {
	buf := boidsAt(t, 0)
	// 14 triangles: 14 separate ink blobs in the field (no two touch at the seed)
	_, ink := inkBox(buf, 0, 30, 399, 281)
	if ink < 14*30 {
		t.Fatalf("%d ink pixels in the field, want 14 filled triangles", ink)
	}
	if _, n := inkBox(buf, 78, 288, 87, 293); n != 60 {
		t.Fatalf("tick 6 holds %d ink pixels, want a filled 10×6 block", n)
	}
}

// OldRow is the flock one step back, with its own trail.
func TestBoidsOldRowIsThePreviousStep(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneBoids)
	for range 3 {
		r.StepBoids()
	}
	oldBuf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.OldRow(y, oldBuf[y*RowBytes:(y+1)*RowBytes])
	}
	if !bytes.Equal(oldBuf, boidsAt(t, 2)) {
		t.Fatal("OldRow after 3 steps is not the render after 2")
	}
}

func TestBoidsStepAllocatesNothing(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneBoids)
	row := make([]byte, RowBytes)
	if n := allocsPerRun(20, func() {
		r.StepBoids()
		for y := range Height {
			r.OldRow(y, row)
		}
		for y := range Height {
			r.Row(y, row)
		}
	}); n != 0 {
		t.Fatalf("a flock step with both planes drawn allocates %v times, want 0", n)
	}
}

// toScene runs the show to the entry of scene and returns the clock after its
// refresh.
func (ls *lifeShow) toScene(t *testing.T, scene int) uint32 {
	t.Helper()
	for ls.Scene() != scene && ls.t < 200_000 {
		ls.run(ls.t + 10)
	}
	if ls.Scene() != scene {
		t.Fatalf("scene %d never came", scene)
	}
	ls.times, ls.gens = ls.times[:0], ls.gens[:0] // what happened on the way is not the scene's
	return ls.since
}

func TestShowBoidsEntersWithOneFullRefreshThenOnePartialPer330ms(t *testing.T) {
	ls := newLifeShow()
	start := ls.toScene(t, SceneBoids)
	full, p0 := ls.refreshes, ls.partials
	ls.times = ls.times[:0]
	ls.run(start + 29_990)
	if got := ls.partials - p0; got != 90 {
		t.Fatalf("%d partial updates in the dwell, want 90", got)
	}
	if ls.times[0]-start != 330 {
		t.Fatalf("first partial %d ms after the entry, want 330", ls.times[0]-start)
	}
	for i := 1; i < len(ls.times); i++ {
		if ls.times[i]-ls.times[i-1] != 330 {
			t.Fatalf("partial %d came %d ms after the one before, want 330", i, ls.times[i]-ls.times[i-1])
		}
	}
	if ls.refreshes != full || ls.Scene() != SceneBoids {
		t.Fatal("a full refresh or a scene change inside the scene")
	}
	ls.run(start + 30_000)
	if ls.Scene() != SceneTitle || ls.refreshes != full+1 {
		t.Fatalf("scene %d after 30 s, want Title with one more full refresh", ls.Scene())
	}
}

func TestShowBoidsPausedKeysStepTheFlockOnce(t *testing.T) {
	ls := newLifeShow()
	start := ls.toScene(t, SceneBoids)
	ls.run(start + 1000)
	ls.press(panel.Confirm, 100)
	s, full, p := ls.r.boids.Steps(), ls.refreshes, ls.partials
	ls.run(ls.t + 5000)
	if ls.partials != p {
		t.Fatal("the flock moves while paused")
	}
	ls.press(panel.Down, 100)
	ls.press(panel.Up, 100)
	if ls.r.boids.Steps() != s+2 || ls.partials != p+2 || ls.refreshes != full || ls.Scene() != SceneBoids {
		t.Fatalf("after down and up while paused: %d steps (want %d), %d partials (want %d), %d refreshes, scene %d",
			ls.r.boids.Steps(), s+2, ls.partials, p+2, ls.refreshes-full, ls.Scene())
	}
}

// Every visit starts from the same seed.
func TestBoidsEveryVisitStartsFromTheSameFlock(t *testing.T) {
	a, b := boidsAt(t, 0), boidsAt(t, 0)
	if !bytes.Equal(a, b) {
		t.Fatal("two entries differ")
	}
}

// The push-apart pass is what keeps the boids BoidMinDist apart; from the seed
// the three steering rules alone happen to do it for 600 steps, so the test
// above never needs the pass. A crowded start does: boid 1 two pixels from
// boid 0 and moving the same way, one step, and the closest pair is at least
// BoidMinDist (with the pass; about 2 px without it).
func TestBoidsSeparationFromACrowdedStart(t *testing.T) {
	var b Boids
	b.Reset()
	f := b.frame(0)
	f[1].x, f[1].y = f[0].x+2*boidFix, f[0].y
	f[1].vx, f[1].vy = f[0].vx, f[0].vy // moving together: only the push-apart pass can separate them
	if d := minDist(&b); d > 2.5 {
		t.Fatalf("the crowded start has its closest pair %.1f px apart, want 2", d)
	}
	b.Step()
	if d := minDist(&b); d < BoidMinDist {
		t.Fatalf("one step from a start with two boids 2 px apart leaves the closest pair %.1f px apart, want at least %d", d, BoidMinDist)
	}
}

// From a hard clump (all fourteen inside one pixel) one step is not enough, two are:
// the closest pair is 8.1 px after one step and 10.1 after two. This is what
// BoidMinDist's comment says.
func TestBoidsClumpNeedsTwoStepsToReachTheMinimum(t *testing.T) {
	var b Boids
	b.Reset()
	f := b.frame(0)
	x0, y0 := f[0].x, f[0].y
	for i := range b.n {
		f[i].x, f[i].y = x0+int32(i%4)*4, y0+int32(i/4)*4 // 4 position units = a quarter pixel
	}
	b.Step()
	one := minDist(&b)
	b.Step()
	two := minDist(&b)
	if two < BoidMinDist || one >= BoidMinDist {
		t.Fatalf("closest pair %.1f px after one step and %.1f px after two, want under %d and at least %d", one, two, BoidMinDist, BoidMinDist)
	}
}
