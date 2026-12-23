package grid

import (
	"math"
	"runtime"
	"sort"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
)

type rayCell struct{ c, r int }

// crossed is the brute-force answer: every cell [c, c+1) × [r, r+1) of a
// cols×rows grid that the ray p + t·d, 0 ≤ t ≤ tEnd, passes through over
// a positive length, ordered by where the ray enters it (float64 slab
// test on every cell).
func crossed(x, y, dx, dy, tEnd float64, cols, rows int) []rayCell {
	type entry struct {
		t float64
		c rayCell
	}
	var hits []entry
	for r := range rows {
		for c := range cols {
			t0, t1 := 0.0, tEnd
			ok := true
			for _, ax := range [2]struct{ p, d, lo float64 }{{x, dx, float64(c)}, {y, dy, float64(r)}} {
				if ax.d == 0 {
					// parallel: half-open membership of the line it runs on
					if ax.p < ax.lo || ax.p >= ax.lo+1 {
						ok = false
					}
					continue
				}
				a, b := (ax.lo-ax.p)/ax.d, (ax.lo+1-ax.p)/ax.d
				t0, t1 = math.Max(t0, math.Min(a, b)), math.Min(t1, math.Max(a, b))
			}
			if ok && t1 > t0 {
				hits = append(hits, entry{t0, rayCell{c, r}})
			}
		}
	}
	sort.Slice(hits, func(i, j int) bool { return hits[i].t < hits[j].t })
	out := make([]rayCell, len(hits))
	for i, h := range hits {
		out[i] = h.c
	}
	return out
}

// walk is the DDA's answer: the cells it visits while their entry is
// before tEnd and they are inside the grid.
func walk(x, y, dx, dy, tEnd float32, cols, rows int) []rayCell {
	var out []rayCell
	d := NewDDA(x, y, dx, dy)
	for d.T < tEnd && d.Col >= 0 && d.Row >= 0 && d.Col < cols && d.Row < rows {
		out = append(out, rayCell{d.Col, d.Row})
		d.Next()
	}
	return out
}

// nearCorner reports whether the ray passes within tol (in t) of a grid
// corner without hitting it exactly: there float32 may legitimately order
// the two crossings either way.
func nearCorner(x, y, dx, dy, tEnd float64) bool {
	if dx == 0 || dy == 0 {
		return false
	}
	var tx, ty []float64
	for k := math.Floor(math.Min(x, x+dx*tEnd)); k <= math.Ceil(math.Max(x, x+dx*tEnd)); k++ {
		tx = append(tx, (k-x)/dx)
	}
	for k := math.Floor(math.Min(y, y+dy*tEnd)); k <= math.Ceil(math.Max(y, y+dy*tEnd)); k++ {
		ty = append(ty, (k-y)/dy)
	}
	for _, a := range tx {
		for _, b := range ty {
			if d := math.Abs(a - b); d != 0 && d < 1e-3 {
				return true
			}
		}
	}
	return false
}

func sameCells(a, b []rayCell) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// Acceptance (ER-066): the DDA visits exactly the cells the ray crosses,
// each once, in order, for random rays and for the hard cases: axis-
// parallel rays (also on a grid line, both directions), rays through grid
// corners exactly (the two side cells are only touched at a point, so not
// crossed), and rays starting on a grid line heading back across it.
func TestDDAVisitsExactlyTheCrossedCells(t *testing.T) {
	const n = 32
	check := func(x, y, dx, dy, tEnd float32) {
		t.Helper()
		want := crossed(float64(x), float64(y), float64(dx), float64(dy), float64(tEnd), n, n)
		if got := walk(x, y, dx, dy, tEnd, n, n); !sameCells(got, want) {
			t.Fatalf("ray (%v,%v)+t(%v,%v), t<%v:\n got  %v\n want %v", x, y, dx, dy, tEnd, got, want)
		}
	}
	// hard cases, exact in float32
	for _, c := range [][5]float32{
		{3.5, 7.5, 1, 0, 20}, {28.5, 7.5, -1, 0, 20}, {7.5, 3.5, 0, 1, 20}, {7.5, 28.5, 0, -1, 20},
		{3.25, 7, 1, 0, 20}, {28.25, 7, -1, 0, 20}, {7, 3.25, 0, 1, 20}, {7, 28.25, 0, -1, 20}, // on a grid line
		{0.5, 0.5, 1, 1, 30}, {30.5, 0.5, -1, 1, 30}, {0.5, 30.5, 1, -1, 30}, {30.5, 30.5, -1, -1, 30}, // through corners
		{5, 5, 1, 1, 20}, {20, 20, -1, -1, 15}, {5, 5, 2, 1, 10}, {12, 9, -1, 3, 6}, // from grid points
		{10, 10.5, -1, 0, 5}, {10.5, 10, 0, -1, 5}, {10, 10, -1, 0.5, 5}, // starting on a line, heading back across
		{1.5, 1.5, 0.25, 0, 100}, {16.5, 16.5, 3, -2, 5},
	} {
		check(c[0], c[1], c[2], c[3], c[4])
	}
	// random rays
	s := uint32(2463534242)
	rnd := func() float32 { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return float32(s) / float32(^uint32(0)) }
	tested := 0
	for range 20000 {
		x, y := 1+30*rnd(), 1+30*rnd()
		a := 2 * math.Pi * rnd()
		dx, dy := float32(math.Cos(float64(a))), float32(math.Sin(float64(a)))
		tEnd := 40 * rnd()
		if nearCorner(float64(x), float64(y), float64(dx), float64(dy), float64(tEnd)) {
			continue
		}
		check(x, y, dx, dy, tEnd)
		tested++
	}
	if tested < 15000 {
		t.Fatalf("only %d of 20000 random rays tested (too many near corners)", tested)
	}
}

// Each step enters the next cell at a T no smaller than the last one, and
// Side says which kind of grid line it crossed.
func TestDDASides(t *testing.T) {
	// slope 1/2 from a cell centre: x lines at t = 0.25, 0.75, 1.25, the
	// y line y = 1 at t = 0.5
	d := NewDDA(0.5, 0.5, 2, 1)
	if d.Side != SideStart || d.T != 0 || d.Col != 0 || d.Row != 0 {
		t.Fatalf("start: %+v", d)
	}
	type step struct {
		c, r int
		t    float32
		side Side
	}
	exp := []step{{1, 0, 0.25, SideX}, {1, 1, 0.5, SideY}, {2, 1, 0.75, SideX}, {3, 1, 1.25, SideX}}
	for i, e := range exp {
		d.Next()
		if got := (step{d.Col, d.Row, d.T, d.Side}); got != e {
			t.Fatalf("step %d: %+v, want %+v", i, got, e)
		}
	}
	// an exact corner: both lines at once, Side X, one diagonal step
	d = NewDDA(0.5, 0.5, 1, 1)
	d.Next()
	if d.Col != 1 || d.Row != 1 || d.T != 0.5 || d.Side != SideX {
		t.Fatalf("corner step: %+v, want cell (1,1) at t 0.5, SideX", d)
	}
	// negative coordinates: the cell is the floor, not truncation
	d = NewDDA(-2.5, 3.5, 1, 0)
	if d.Col != -3 || d.Row != 3 {
		t.Fatalf("start at (−2.5, 3.5): cell (%d,%d), want (−3,3)", d.Col, d.Row)
	}
	d.Next()
	if d.Col != -2 || d.T != 0.5 {
		t.Fatalf("after (−2.5, 3.5): cell %d at t %v, want −2 at 0.5", d.Col, d.T)
	}
}

// room is a 10×10 grid with walls all round (value 1) and one pillar of
// value 2 at column 7, row 5.
func room() mat.Matrix {
	m := mat.New(10, 10)
	for i := range 10 {
		m[0][i], m[9][i], m[i][0], m[i][9] = 1, 1, 1, 1
	}
	m[5][7] = 2
	return m
}

// Cast finds the first occupied cell, the distance along a unit ray, the
// side and the cell's value, and where on the face it hit (U).
func TestCast(t *testing.T) {
	m := room()
	// east from (5.5, 5.5): the pillar's west face at x = 7
	h, ok := Cast(m, 5.5, 5.5, 1, 0, 0.5, 100)
	if !ok || h.Col != 7 || h.Row != 5 || h.T != 1.5 || h.Side != SideX || h.Value != 2 || h.U != 0.5 {
		t.Fatalf("east to the pillar: %+v %v", h, ok)
	}
	// north (−y) from (5.5, 5.5): the wall row 0, face y = 1
	h, ok = Cast(m, 5.5, 5.5, 0, -1, 0.5, 100)
	if !ok || h.Col != 5 || h.Row != 0 || h.T != 4.5 || h.Side != SideY || h.Value != 1 || h.U != 0.5 {
		t.Fatalf("north to the wall: %+v %v", h, ok)
	}
	// at an angle θ to the east wall (face x = 9), clear of the pillar and
	// the other walls: T = 3.5/cos θ
	for _, c := range []struct{ deg, y0 float64 }{{10, 2.5}, {25, 2.5}, {40, 2.5}, {-30, 4.5}, {-15, 4.5}} {
		th := c.deg * math.Pi / 180
		h, ok = Cast(m, 5.5, float32(c.y0), float32(math.Cos(th)), float32(math.Sin(th)), 0.5, 100)
		want := 3.5 / math.Cos(th)
		if !ok || h.Col != 9 || h.Side != SideX || math.Abs(float64(h.T)-want) > 1e-5 {
			t.Fatalf("θ %v°: %+v %v, want the east wall at T %v", c.deg, h, ok, want)
		}
		if u := float64(h.U); math.Abs(u-math.Mod(c.y0+want*math.Sin(th), 1)) > 1e-5 {
			t.Fatalf("θ %v°: U %v", c.deg, u)
		}
	}
	// maxT shorter than the wall: no hit
	if h, ok := Cast(m, 5.5, 5.5, 0, -1, 0.5, 4); ok {
		t.Fatalf("beyond maxT: %+v", h)
	}
	// a wall exactly at maxT is reached
	if h, ok := Cast(m, 5.5, 5.5, 0, -1, 0.5, 4.5); !ok || h.T != 4.5 {
		t.Fatalf("wall at maxT: %+v %v", h, ok)
	}
	// leaving the grid with no wall on the way: no hit
	open := mat.New(4, 4)
	if h, ok := Cast(open, 1.5, 1.5, 1, 0.3, 0.5, 100); ok {
		t.Fatalf("open grid: %+v", h)
	}
	// starting inside a wall: a hit at T 0
	if h, ok := Cast(m, 7.5, 5.5, 1, 0, 0.5, 100); !ok || h.T != 0 || h.Side != SideStart || h.Col != 7 {
		t.Fatalf("inside the pillar: %+v %v", h, ok)
	}
	// starting outside the grid, or a zero direction: no hit
	for _, c := range [][4]float32{{-1, 5, 1, 0}, {5, 11, 0, -1}, {5.5, 5.5, 0, 0}} {
		if h, ok := Cast(m, c[0], c[1], c[2], c[3], 0.5, 100); ok {
			t.Fatalf("Cast(%v): %+v", c, h)
		}
	}
	// the threshold: the pillar (2) is above 1.5, the walls (1) are not
	if h, ok := Cast(m, 5.5, 5.5, 1, 0, 1.5, 100); !ok || h.Value != 2 {
		t.Fatalf("threshold 1.5 east: %+v %v", h, ok)
	}
	if h, ok := Cast(m, 5.5, 5.5, 0, -1, 1.5, 100); ok {
		t.Fatalf("threshold 1.5 north (walls are 1): %+v", h)
	}
	// occupied means above the threshold: walls of 1 with threshold 1 are open
	if h, ok := Cast(m, 5.5, 5.5, 0, -1, 1, 100); ok {
		t.Fatalf("threshold 1 north (walls are 1): %+v", h)
	}
}

// Cast and the DDA allocate nothing (owner's rule): raw mallocs over
// 10,000 casts in all directions.
func TestCastDoesNotAllocate(t *testing.T) {
	m := room()
	var before, after runtime.MemStats
	sink := float32(0)
	runtime.ReadMemStats(&before)
	for i := range 10000 {
		a := float64(i) * 0.000628
		h, _ := Cast(m, 4.5, 4.5, float32(math.Cos(a)), float32(math.Sin(a)), 0.5, 100)
		sink += h.T
	}
	runtime.ReadMemStats(&after)
	if n := after.Mallocs - before.Mallocs; n != 0 {
		t.Fatalf("%d allocations in 10000 casts", n)
	}
	if sink == 0 {
		t.Fatal("no distances")
	}
}

// BenchmarkCast: one ray across the 10×10 room.
func BenchmarkCast(b *testing.B) {
	m := room()
	i := 0
	for b.Loop() {
		a := float64(i%360) * math.Pi / 180
		Cast(m, 4.5, 4.5, float32(math.Cos(a)), float32(math.Sin(a)), 0.5, 100)
		i++
	}
}
