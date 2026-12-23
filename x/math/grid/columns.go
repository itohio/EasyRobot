package grid

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/mat"
)

// Camera is a viewer for a 2.5D (ray-casting) view, in cells: the
// position, a unit view direction, and the camera plane, perpendicular to
// the direction with length tan(fov/2). In a grid drawn with rows going
// down, the plane points to the left of the view.
type Camera struct {
	X, Y           float32
	DirX, DirY     float32
	PlaneX, PlaneY float32
}

// NewCamera looks from (x, y) at angle (radians, from +x towards +y) with
// a horizontal field of view fov (radians, below π).
func NewCamera(x, y, angle, fov float32) Camera {
	s, c := math32.Sincos(angle)
	k := math32.Tan(fov / 2)
	return Camera{X: x, Y: y, DirX: c, DirY: s, PlaneX: -s * k, PlaneY: c * k}
}

// Columns casts one ray per element of hits, column i through the camera
// plane at (2i+1)/n − 1 (column 0 at the left), and stores the first hit
// above occupied. Each ray's direction is Dir + camX·Plane, not a unit
// vector, so T is the perpendicular distance to the camera plane: the
// fish-eye-corrected distance a column height is made from (a flat wall
// gets a constant height). maxT is in the same perpendicular units. A
// column with no hit gets T = +Inf and Col, Row = −1. No allocation.
func Columns(m mat.Matrix, c Camera, occupied, maxT float32, hits []Hit) {
	n := float32(len(hits))
	for i := range hits {
		camX := float32(2*i+1)/n - 1
		h, ok := Cast(m, c.X, c.Y, c.DirX+c.PlaneX*camX, c.DirY+c.PlaneY*camX, occupied, maxT)
		if !ok {
			h = Hit{Col: -1, Row: -1, T: math32.Inf(1)}
		}
		hits[i] = h
	}
}

// MaxColumnHeight caps ColumnHeight for walls at or next to the camera.
const MaxColumnHeight = 1 << 16

// ColumnHeight is the on-screen height, in pixels, of a wall one cell high
// at perpendicular distance t on a screenH-pixel screen: screenH/t,
// truncated, 0 for a miss (t = +Inf), at most MaxColumnHeight.
func ColumnHeight(screenH int, t float32) int {
	if !(t < math32.Inf(1)) { // +Inf or NaN: nothing seen
		return 0
	}
	if t <= 0 {
		return MaxColumnHeight
	}
	h := float32(screenH) / t
	if h >= MaxColumnHeight {
		return MaxColumnHeight
	}
	return int(h)
}
