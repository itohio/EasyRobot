package demo

import (
	"bytes"
	"os"
	"path/filepath"
	"testing"

	"github.com/itohio/EasyRobot/drivers/panel"
)

// lifeAt renders seed after gens generations through Row, rows in order.
func lifeAt(t testing.TB, seed, gens int) []byte {
	t.Helper()
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneLife)
	r.SelectSeed(seed)
	for range gens {
		r.StepLife()
	}
	buf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.Row(y, buf[y*RowBytes:(y+1)*RowBytes])
	}
	return buf
}

var lifeGoldens = []struct {
	name       string
	seed, gens int
}{
	{"scene5-soup-0.png", SeedSoup, 0},
	{"scene5-soup-10.png", SeedSoup, 10},
	{"scene5-gun-0.png", SeedGun, 0},
	{"scene5-gun-10.png", SeedGun, 10},
	{"scene5-rpentomino-0.png", SeedRPentomino, 0},
	{"scene5-rpentomino-10.png", SeedRPentomino, 10},
	{"scene5-acorn-0.png", SeedAcorn, 0},
	{"scene5-acorn-10.png", SeedAcorn, 10},
}

// Life's goldens, byte for byte; remake with DEMO_UPDATE_GOLDEN=1 after
// looking at the PNGs.
func TestLifeMatchesTheGoldenRenders(t *testing.T) {
	update := os.Getenv("DEMO_UPDATE_GOLDEN") != ""
	for _, g := range lifeGoldens {
		path := filepath.Join("testdata", g.name)
		got := lifeAt(t, g.seed, g.gens)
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

// setCells makes the field exactly these cells.
func setCells(l *Life, cells [][2]int) {
	l.clear()
	for _, c := range cells {
		l.set(c[0], c[1])
	}
}

func TestLifeBlinkerOscillatesWithPeriodTwo(t *testing.T) {
	var l Life
	setCells(&l, [][2]int{{10, 10}, {11, 10}, {12, 10}})
	if l.Still() {
		t.Fatal("a fresh field is not still")
	}
	l.Step() // vertical
	if !l.alive(11, 9, false) || !l.alive(11, 11, false) || l.alive(10, 10, false) || l.Population() != 3 {
		t.Fatalf("blinker gen 1 is not vertical")
	}
	if l.Still() {
		t.Fatal("blinker flagged after one step; it has changed")
	}
	l.Step() // horizontal again: repeats gen 0
	if !l.alive(10, 10, false) || !l.alive(12, 10, false) || l.alive(11, 9, false) {
		t.Fatalf("blinker gen 2 is not horizontal")
	}
	if !l.Still() {
		t.Fatal("blinker repeating with period 2 not detected")
	}
}

func TestLifeBlockIsStillAtOnce(t *testing.T) {
	var l Life
	setCells(&l, [][2]int{{5, 5}, {6, 5}, {5, 6}, {6, 6}})
	l.Step()
	if !l.Still() || l.Population() != 4 {
		t.Fatalf("block: still=%v population %d, want still and 4", l.Still(), l.Population())
	}
}

// Populations of the three seeds over generations 0–10, from an independent
// plain-Go-map run of the rules on an unbounded plane.
func TestLifeSeedPopulations(t *testing.T) {
	want := map[int][]int{
		SeedGun:        {36, 39, 43, 48, 51, 44, 51, 48, 61, 42, 48},
		SeedRPentomino: {5, 6, 7, 9, 8, 9, 12, 11, 18, 11, 11},
		SeedAcorn:      {7, 8, 10, 11, 11, 13, 15, 15, 18, 20, 30},
	}
	for seed, pops := range want {
		var l Life
		l.Load(seed)
		for g, p := range pops {
			if g > 0 {
				l.Step()
			}
			if l.Population() != p || l.Gen() != g {
				t.Fatalf("seed %d gen %d: population %d gen %d, want %d", seed, g, l.Population(), l.Gen(), p)
			}
		}
	}
}

// A live cell is a filled 4×4 block at (4x, 30+4y), nothing between cells.
func TestLifeCellsAreFilledBlocksWithoutGridlines(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneLife)
	r.life.clear()
	r.life.set(0, 0)
	r.life.set(1, 0)
	r.life.set(99, 62)
	buf := make([]byte, RowBytes*Height)
	for y := range Height {
		r.Row(y, buf[y*RowBytes:(y+1)*RowBytes])
	}
	box, n := inkBox(buf, 0, 30, 399, 281)
	if n != 3*16 {
		t.Fatalf("%d ink pixels in the field, want 48", n)
	}
	if box != (rect{0, 30, 399, 281}) {
		t.Fatalf("ink box %+v, want corners x 0–399, y 30–281", box)
	}
	if _, n := inkBox(buf, 0, 30, 7, 33); n != 32 {
		t.Fatalf("the first two cells hold %d ink pixels, want 32 (one 8×4 run)", n)
	}
	if _, n := inkBox(buf, 396, 278, 399, 281); n != 16 {
		t.Fatalf("the last cell holds %d, want 16", n)
	}
}

func TestLifeSceneFurnitureAndSeedNames(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	titles := map[int]string{}
	var bufs [Seeds + 1][]byte
	for v := range Seeds + 1 {
		r.SetScene(SceneLife) // one entry per visit: the seeds in turn
		buf := make([]byte, RowBytes*Height)
		for y := range Height {
			r.Row(y, buf[y*RowBytes:(y+1)*RowBytes])
		}
		bufs[v] = buf
		titles[v] = r.life.Name()
	}
	if titles[0] != "Soup" || titles[1] != "Glider gun" || titles[2] != "R-pentomino" || titles[3] != "Acorn" || titles[4] != "Soup" {
		t.Fatalf("seeds in turn: %v", titles)
	}
	if !bytes.Equal(bufs[0], bufs[4]) || bytes.Equal(bufs[0], bufs[1]) {
		t.Fatal("the fifth visit must show the first seed again, and the seeds must differ")
	}
	// Footer tick 5 (ux's run number) is the filled one: a 10×6 block at x 8+14·4, y 288.
	if _, n := inkBox(bufs[0], 64, 288, 73, 293); n != 60 {
		t.Fatalf("tick 5 holds %d ink pixels, want a filled 10×6 block (60)", n)
	}
	if _, n := inkBox(bufs[0], 8, 288, 17, 293); n == 60 {
		t.Fatal("tick 1 is filled on the Life scene")
	}
	// The title band carries the seed's name: more ink than "Life" alone would.
	_, withName := inkBox(bufs[0], 0, 0, 399, 24)
	_, other := inkBox(bufs[3], 0, 0, 399, 24)
	if withName == other || withName < 200 {
		t.Fatalf("title band ink %d (soup) %d (acorn): the names must differ", withName, other)
	}
}

// OldRow is the generation before the last step: what the panel's old plane
// must hold for a partial update.
func TestOldRowIsThePreviousGeneration(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneLife)
	r.SelectSeed(SeedRPentomino)
	r.StepLife()
	oldBuf, newBuf := make([]byte, RowBytes*Height), make([]byte, RowBytes*Height)
	for y := range Height {
		r.OldRow(y, oldBuf[y*RowBytes:(y+1)*RowBytes])
	}
	for y := range Height {
		r.Row(y, newBuf[y*RowBytes:(y+1)*RowBytes])
	}
	if !bytes.Equal(oldBuf, lifeAt(t, SeedRPentomino, 0)) {
		t.Fatal("OldRow is not generation 0 after one step")
	}
	if !bytes.Equal(newBuf, lifeAt(t, SeedRPentomino, 1)) {
		t.Fatal("Row is not generation 1 after one step")
	}
}

func TestLifeStepAllocatesNothing(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	r.SetScene(SceneLife)
	r.SelectSeed(SeedGun)
	row := make([]byte, RowBytes)
	if n := allocsPerRun(20, func() {
		r.StepLife()
		for y := range Height {
			r.OldRow(y, row)
		}
		for y := range Height {
			r.Row(y, row)
		}
	}); n != 0 {
		t.Fatalf("a Life step with both planes drawn allocates %v times, want 0", n)
	}
}

// lifeShow is a fake show that counts partial updates and records the
// generation each drew.
type lifeShow struct {
	*fakeShow
	partials int
	times    []uint32
	gens     []int
}

func newLifeShow() *lifeShow {
	ls := &lifeShow{fakeShow: newFakeShow(), times: make([]uint32, 0, 256), gens: make([]int, 0, 256)}
	var row [RowBytes]byte
	ls.Show.Partial = func(oldRow, newRow func(y int, dst []byte)) error {
		for y := range Height {
			oldRow(y, row[:])
		}
		for y := range Height {
			newRow(y, row[:])
		}
		ls.partials++
		ls.times = append(ls.times, ls.t)
		ls.gens = append(ls.gens, ls.r.life.Gen())
		return nil
	}
	return ls
}

// toLife runs the show to the entry of the Life scene and returns the time
// its refresh ended.
func (ls *lifeShow) toLife(t *testing.T) uint32 {
	t.Helper()
	ls.toScene(t, SceneLife) // Title 6 s, Type 10 s, Picture 12 s, each counted from the end of its refresh at t=10
	if ls.Scene() != SceneLife {
		t.Fatalf("scene %d at 16 s, want Life", ls.Scene())
	}
	return ls.since
}

func TestShowLifeEntersWithOneFullRefreshThenOnePartialPer330ms(t *testing.T) {
	ls := newLifeShow()
	start := ls.toLife(t)
	full := ls.refreshes
	partials := ls.partials
	ls.run(start + 320)
	if ls.partials != partials {
		t.Fatal("a partial update before 330 ms")
	}
	ls.run(start + 330)
	if ls.partials != partials+1 {
		t.Fatalf("%d partials at 330 ms, want one", ls.partials-partials)
	}
	ls.run(start + 29_990)
	if got, want := ls.partials-partials, 90; got != want {
		t.Fatalf("%d partials in the dwell, want %d", got, want)
	}
	for i := 1; i < len(ls.times); i++ {
		if ls.times[i]-ls.times[i-1] != 330 {
			t.Fatalf("partial %d came %d ms after the one before, want 330", i, ls.times[i]-ls.times[i-1])
		}
	}
	if ls.refreshes != full {
		t.Fatal("a full refresh inside the scene")
	}
	ls.run(start + 30_000)
	if ls.Scene() != SceneBoids || ls.refreshes != full+1 {
		t.Fatalf("scene %d, %d full refreshes after the dwell: want Boids with one more", ls.Scene(), ls.refreshes-full)
	}
	if ls.gens[len(ls.gens)-1] != 90 {
		t.Fatalf("last generation %d, want 90", ls.gens[len(ls.gens)-1])
	}
}

func TestShowLifeEndsEarlyWhenTheFieldGoesStill(t *testing.T) {
	ls := newLifeShow()
	start := ls.toLife(t)
	full, p0 := ls.refreshes, ls.partials
	setCells(&ls.r.life, [][2]int{{50, 30}, {51, 30}, {50, 31}, {51, 31}}) // a block
	for ls.Scene() == SceneLife && ls.t < start+5000 {
		ls.run(ls.t + 10)
	}
	if ls.Scene() != SceneBoids || ls.refreshes != full+1 {
		t.Fatalf("scene %d after a still field, want Boids (left early)", ls.Scene())
	}
	if ls.partials-p0 != 1 {
		t.Fatalf("%d partials, want the one step that found it still", ls.partials-p0)
	}
}

func TestShowLifeSeedsComeInTurnOnEachVisit(t *testing.T) {
	ls := newLifeShow()
	var seen []string
	for range 5 {
		ls.run(ls.t + 1) // advance past the last entry
		for ls.Scene() != SceneLife {
			ls.run(ls.t + 10)
		}
		seen = append(seen, ls.r.life.Name())
		for ls.Scene() == SceneLife {
			ls.run(ls.t + 10)
		}
	}
	want := []string{"Soup", "Glider gun", "R-pentomino", "Acorn", "Soup"}
	for i := range want {
		if seen[i] != want[i] {
			t.Fatalf("visits %v, want %v", seen, want)
		}
	}
}

// Paused, down and up step one generation as a partial update; the scene
// stays, no full refresh, and the dwell clock stays stopped.
func TestShowLifePausedKeysStepOneGeneration(t *testing.T) {
	ls := newLifeShow()
	start := ls.toLife(t)
	ls.run(start + 1000) // 3 generations
	ls.press(panel.Confirm, 100)
	g, full, p := ls.r.life.Gen(), ls.refreshes, ls.partials
	ls.run(ls.t + 5000)
	if ls.partials != p || ls.r.life.Gen() != g {
		t.Fatal("generations advance while paused")
	}
	ls.press(panel.Down, 100)
	ls.press(panel.Up, 100)
	if ls.r.life.Gen() != g+2 || ls.partials != p+2 || ls.refreshes != full || ls.Scene() != SceneLife {
		t.Fatalf("after down and up while paused: gen %d (want %d), %d partials (want %d), %d refreshes (want %d), scene %d",
			ls.r.life.Gen(), g+2, ls.partials, p+2, ls.refreshes, full, ls.Scene())
	}
	ls.press(panel.Confirm, 100)
	ls.run(ls.t + 400)
	if ls.partials <= p+2 {
		t.Fatal("generations do not resume")
	}
}

// With no Partial set (the firmware before the driver has the update) the
// scene shows its first generation and the dwell still runs.
func TestShowLifeWithoutPartialShowsGenerationZero(t *testing.T) {
	f := newFakeShow()
	for f.Scene() != SceneLife {
		f.run(f.t + 10)
	}
	start := f.since
	f.run(start + 29_000)
	if f.Scene() != SceneLife || f.r.life.Gen() != 0 {
		t.Fatalf("scene %d gen %d, want Life at generation 0", f.Scene(), f.r.life.Gen())
	}
	f.run(start + 30_000)
	if f.Scene() != SceneBoids {
		t.Fatal("the dwell did not end")
	}
}

func TestShowLifeLoopAllocatesNothing(t *testing.T) {
	ls := newLifeShow()
	ls.toLife(t)
	ls.times, ls.gens = make([]uint32, 0, 1<<16), make([]int, 0, 1<<16)
	if n := allocsPerRun(5, func() {
		for range 40 {
			ls.t += 10
			ls.Step()
		}
	}); n != 0 {
		t.Fatalf("40 passes of the loop with Life stepping allocate %v times, want 0", n)
	}
	if ls.partials == 0 {
		t.Fatal("the loop never stepped")
	}
}

// The field is bounded: cells outside it are dead, so a glider sent into a
// corner does not wrap round to the far side. On a torus it would travel for
// ever with five cells; here it ends in the corner as a block that does not
// change. A torus variant of `neighbours` passes every other test of the
// scene, which is why this one exists.
func TestLifeGliderDiesInTheCornerOfTheBoundedField(t *testing.T) {
	var l Life
	x0, y0 := LifeCols-8, LifeRows-8 // heading down and to the right
	setCells(&l, [][2]int{{x0 + 1, y0}, {x0 + 2, y0 + 1}, {x0, y0 + 2}, {x0 + 1, y0 + 2}, {x0 + 2, y0 + 2}})
	if l.Population() != 5 {
		t.Fatalf("a glider has %d cells, want 5", l.Population())
	}
	for range 80 {
		l.Step()
	}
	if !l.Still() || l.Population() >= 5 {
		t.Fatalf("after 80 generations: still %v, population %d, want the glider dead in the corner (still, fewer than 5 cells)", l.Still(), l.Population())
	}
	for y := range LifeRows {
		for x := range LifeCols {
			if l.alive(x, y, false) && (x < LifeCols-8 || y < LifeRows-8) {
				t.Fatalf("a cell lives at (%d,%d), away from the corner it was sent into", x, y)
			}
		}
	}
}

// Nothing is a neighbour across the edge: a vertical bar of three cells down
// the last column makes no cell in the first column.
func TestLifeEdgeCellsHaveNoNeighboursOnTheFarSide(t *testing.T) {
	var l Life
	setCells(&l, [][2]int{{LifeCols - 1, 10}, {LifeCols - 1, 11}, {LifeCols - 1, 12}})
	l.Step()
	if l.alive(0, 11, false) {
		t.Fatalf("cell (0,11) was born from three cells in the last column: the field wraps")
	}
	if p := l.Population(); p != 2 {
		t.Fatalf("population %d after one step of a bar on the edge, want 2 (the bounded rule: (99,11) lives, (98,11) is born)", p)
	}
}

// The soup: 30 % of the 6,300 cells live, from a fixed seed.
func TestSoupIsThirtyPercentFromAFixedSeed(t *testing.T) {
	var l Life
	l.Load(SeedSoup)
	want := LifeCols * LifeRows * 30 / 100 // 1,890
	if n := l.Population(); n < want-want/100 || n > want+want/100 {
		t.Fatalf("soup holds %d live cells, want %d within 1 %%", n, want)
	}
	if l.Name() != "Soup" || seeds[SeedSoup].title != "Life: Soup" {
		t.Fatalf("soup is named %q, title %q", l.Name(), seeds[SeedSoup].title)
	}
}

// Every edge row and column has live cells, so the field is drawn to all four
// of its edges from the first generation.
func TestSoupReachesEveryEdge(t *testing.T) {
	var l Life
	l.Load(SeedSoup)
	var top, bottom, left, right int
	for x := range LifeCols {
		if l.alive(x, 0, false) {
			top++
		}
		if l.alive(x, LifeRows-1, false) {
			bottom++
		}
	}
	for y := range LifeRows {
		if l.alive(0, y, false) {
			left++
		}
		if l.alive(LifeCols-1, y, false) {
			right++
		}
	}
	if top == 0 || bottom == 0 || left == 0 || right == 0 {
		t.Fatalf("live cells on the edges: top %d bottom %d left %d right %d, want all above 0", top, bottom, left, right)
	}
}

// The same soup every time, and every visit: loading it twice, with other
// seeds between, gives identical planes.
func TestSoupIsTheSameEveryTime(t *testing.T) {
	var a, b Life
	a.Load(SeedSoup)
	b.Load(SeedGun)
	b.Step()
	b.Load(SeedSoup)
	if a.p[a.cur] != b.p[b.cur] {
		t.Fatal("two loads of the soup differ")
	}
	if !bytes.Equal(lifeAt(t, SeedSoup, 0), lifeAt(t, SeedSoup, 0)) {
		t.Fatal("two renders of the soup differ")
	}
}

// Populations of generations 0–10 from an independent run in Python of the
// same xorshift32 (seed 0xA5A5A5A5, a cell live when the draw mod 100 is under
// 30, rows top to bottom) and of the rules on the bounded field.
func TestSoupPopulationsMatchAnIndependentRun(t *testing.T) {
	want := []int{1885, 1980, 1730, 1666, 1719, 1575, 1511, 1463, 1385, 1328, 1303}
	var l Life
	l.Load(SeedSoup)
	for g, p := range want {
		if g > 0 {
			l.Step()
		}
		if l.Population() != p {
			t.Fatalf("soup generation %d: population %d, want %d", g, l.Population(), p)
		}
	}
}

// The soup does not settle inside the dwell (90 steps): the scene would end
// early on a still or period-2 field.
func TestSoupKeepsMovingForTheDwell(t *testing.T) {
	var l Life
	l.Load(SeedSoup)
	for range 90 {
		l.Step()
		if l.Still() {
			t.Fatalf("the soup is still or period 2 at generation %d", l.Gen())
		}
	}
}

// Loading the soup, like every seed, and stepping it allocate nothing.
func TestSoupLoadAndStepAllocateNothing(t *testing.T) {
	var r Renderer
	r.Init(testBuildID)
	row := make([]byte, RowBytes)
	if n := testing.AllocsPerRun(10, func() {
		for range Seeds { // one visit of each seed, the soup first
			r.SetScene(SceneLife)
			r.StepLife()
			for y := range Height {
				r.Row(y, row)
			}
		}
	}); n != 0 {
		t.Fatalf("a visit of every seed with a step and a frame allocates %v times, want 0", n)
	}
}
