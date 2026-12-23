package grid

import (
	"math"
	"runtime"
	"testing"
)

// NewCamera: a unit direction at the angle, and the camera plane
// perpendicular to it (to the left of the view in a grid drawn with rows
// going down) with length tan(fov/2).
func TestNewCamera(t *testing.T) {
	c := NewCamera(5.5, 5.5, 0, math.Pi/2)
	if c.X != 5.5 || c.Y != 5.5 || c.DirX != 1 || c.DirY != 0 || c.PlaneX != 0 || math.Abs(float64(c.PlaneY)-1) > 1e-6 {
		t.Fatalf("east, 90°: %+v", c)
	}
	c = NewCamera(2, 3, math.Pi/2, math.Pi/3)
	if math.Abs(float64(c.DirX)) > 1e-6 || math.Abs(float64(c.DirY)-1) > 1e-6 ||
		math.Abs(float64(c.PlaneX)+math.Tan(math.Pi/6)) > 1e-6 || math.Abs(float64(c.PlaneY)) > 1e-6 {
		t.Fatalf("south (+y), 60°: %+v", c)
	}
}

// Acceptance (ER-066): column heights are fish-eye corrected. In the
// hand-built room, a viewer at (5.5, 5.5) looking east with a 90° view sees
// the pillar's face x = 7 in the two middle columns of eight and the east
// wall x = 9 in the others; every column's T is the perpendicular
// distance to the camera plane, 1.5 and 3.5 exactly, so a flat wall comes
// out flat (constant height) instead of bowed.
func TestColumnsAreFishEyeCorrected(t *testing.T) {
	m := room()
	c := NewCamera(5.5, 5.5, 0, math.Pi/2)
	hits := make([]Hit, 8)
	Columns(m, c, 0.5, 100, hits)
	for i, h := range hits {
		want, col := float32(3.5), 9
		if i == 3 || i == 4 {
			want, col = 1.5, 7
		}
		if h.T != want || h.Col != col || h.Side != SideX {
			t.Fatalf("column %d: %+v, want col %d at perpendicular %v", i, h, col, want)
		}
	}
	if h := ColumnHeight(240, hits[0].T); h != 68 {
		t.Fatalf("height of the wall at 3.5 on a 240-pixel screen: %d, want 68", h)
	}
	if h := ColumnHeight(240, hits[3].T); h != 160 {
		t.Fatalf("height of the pillar at 1.5: %d, want 160", h)
	}
	// column 0 is the left of the view: looking east in a y-down grid, north
	if hits[0].Row >= 5 || hits[7].Row <= 5 {
		t.Fatalf("column 0 row %d, column 7 row %d: want column 0 north (smaller rows)", hits[0].Row, hits[7].Row)
	}
}

// For any viewer and view angle, each column's T equals the Euclidean
// distance along that column's ray times the cosine of its angle to the
// view direction (the fish-eye correction), and the cell is the one Cast
// finds along the same ray.
func TestColumnsMatchCastTimesCosine(t *testing.T) {
	m := room()
	hits := make([]Hit, 64)
	for _, v := range [][4]float64{{5.5, 5.5, 0.3, 1.2}, {2.2, 7.7, -2, 1.0}, {4, 4, math.Pi / 2, math.Pi / 3}, {6.6, 2.4, 3, 1.5}} {
		c := NewCamera(float32(v[0]), float32(v[1]), float32(v[2]), float32(v[3]))
		Columns(m, c, 0.5, 100, hits)
		for i, h := range hits {
			camX := (2*float64(i)+1)/float64(len(hits)) - 1
			rx := float64(c.DirX) + float64(c.PlaneX)*camX
			ry := float64(c.DirY) + float64(c.PlaneY)*camX
			n := math.Hypot(rx, ry)
			e, ok := Cast(m, c.X, c.Y, float32(rx/n), float32(ry/n), 0.5, 100)
			cos := (rx*float64(c.DirX) + ry*float64(c.DirY)) / n
			if !ok || e.Col != h.Col || e.Row != h.Row || math.Abs(float64(h.T)-float64(e.T)*cos) > 1e-4 {
				t.Fatalf("viewer %v column %d: %+v; Cast along the ray %+v, ×cos %v", v, i, h, e, float64(e.T)*cos)
			}
		}
	}
}

// A column that sees no wall within maxT is marked: T is +Inf and Col and
// Row are −1; its height is 0. Heights clamp instead of overflowing near
// the camera.
func TestColumnsMissAndHeightLimits(t *testing.T) {
	m := room()
	hits := make([]Hit, 4)
	Columns(m, NewCamera(5.5, 5.5, 0, 1), 0.5, 1, hits) // nothing within 1 cell
	for i, h := range hits {
		if !math.IsInf(float64(h.T), 1) || h.Col != -1 || h.Row != -1 {
			t.Fatalf("column %d: %+v, want a miss", i, h)
		}
		if ColumnHeight(240, h.T) != 0 {
			t.Fatalf("miss height %d", ColumnHeight(240, h.T))
		}
	}
	if h := ColumnHeight(240, 0); h != MaxColumnHeight {
		t.Fatalf("height at T 0: %d, want MaxColumnHeight", h)
	}
	if h := ColumnHeight(240, 1e-9); h != MaxColumnHeight {
		t.Fatalf("height at T 1e-9: %d, want MaxColumnHeight", h)
	}
}

// Columns allocates nothing: raw mallocs over 100 frames of 320 columns.
func TestColumnsDoNotAllocate(t *testing.T) {
	m := room()
	hits := make([]Hit, 320)
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	for f := range 100 {
		Columns(m, NewCamera(4.5, 4.5, float32(f)*0.06, 1.2), 0.5, 100, hits)
	}
	runtime.ReadMemStats(&after)
	if n := after.Mallocs - before.Mallocs; n != 0 {
		t.Fatalf("%d allocations in 100 frames", n)
	}
}

// BenchmarkColumns320: one frame of the badge's 320 columns in the room.
func BenchmarkColumns320(b *testing.B) {
	m := room()
	hits := make([]Hit, 320)
	c := NewCamera(4.5, 4.5, 0.4, 1.2)
	for b.Loop() {
		Columns(m, c, 0.5, 100, hits)
	}
}
