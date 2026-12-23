package grid

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/mat"
)

// Side is the kind of grid line a ray crossed to enter a cell.
type Side uint8

const (
	SideStart Side = iota // the cell the ray starts in
	SideX                 // a vertical line (x = const): the cell's west or east face
	SideY                 // a horizontal line (y = const): the north or south face
)

// DDA walks the cells a ray p + t·d crosses, in order, each exactly once
// (Amanatides–Woo). Coordinates are in cells: x along columns, y along
// rows, so cell (Col, Row) is [Col, Col+1) × [Row, Row+1) and a matrix
// grid is m[Row][Col].
//
// The start cell is the one the ray goes into from p, so a ray starting on
// a grid line and heading back across it starts on the far side. A ray
// through a grid corner exactly steps diagonally, without visiting the two
// cells it only touches at that point; the step reports SideX. All state is
// in the value: no allocation.
type DDA struct {
	Col, Row int
	T        float32 // ray parameter at which the ray entered the cell (0 at the start)
	Side     Side    // what it crossed to enter

	stepX, stepY   int
	tMaxX, tMaxY   float32 // t of the next vertical and horizontal line
	tDeltaX, tDelt float32 // t between lines
}

// NewDDA starts a walk from (x, y) along (dx, dy). The direction need not
// be a unit vector: T is in units of its length. A zero component never
// crosses lines of that kind.
func NewDDA(x, y, dx, dy float32) DDA {
	d := DDA{Col: floor(x), Row: floor(y), Side: SideStart}
	d.stepX, d.tMaxX, d.tDeltaX, d.Col = axis(x, dx, d.Col)
	d.stepY, d.tMaxY, d.tDelt, d.Row = axis(y, dy, d.Row)
	return d
}

// axis sets up one axis: the step, the t of the first line, the t between
// lines, and the start cell (moved back by one when p sits on a line the
// ray heads back across).
func axis(p, dp float32, c int) (step int, tMax, tDelta float32, cell int) {
	switch {
	case dp > 0:
		return 1, (float32(c+1) - p) / dp, 1 / dp, c
	case dp < 0:
		if float32(c) == p {
			c--
		}
		return -1, (p - float32(c)) / -dp, -1 / dp, c
	}
	inf := math32.Inf(1)
	return 0, inf, inf, c
}

func floor(v float32) int {
	i := int(v)
	if float32(i) > v {
		i--
	}
	return i
}

// cornerTol is how close, relative to t, the next vertical and horizontal
// crossings must be to count as one corner: the tMax sums gather rounding
// (a ray of slope 3 from a grid point reaches its corner at t = 3 with
// tMaxY = 3 ± a few ulps). Only crossings closer than 1e-5 of t are
// merged, so at most a 1e-5-cell sliver of a cell can be skipped.
const cornerTol = 1e-5

// Next moves to the next cell the ray crosses.
func (d *DDA) Next() {
	dt := d.tMaxX - d.tMaxY
	tol := cornerTol * min(d.tMaxX, d.tMaxY)
	switch {
	case dt < -tol:
		d.Col += d.stepX
		d.T = d.tMaxX
		d.tMaxX += d.tDeltaX
		d.Side = SideX
	case dt > tol:
		d.Row += d.stepY
		d.T = d.tMaxY
		d.tMaxY += d.tDelt
		d.Side = SideY
	default: // through a corner: both at once
		d.Col += d.stepX
		d.Row += d.stepY
		d.T = min(d.tMaxX, d.tMaxY)
		d.tMaxX += d.tDeltaX
		d.tMaxY += d.tDelt
		d.Side = SideX
	}
}

// Hit is where a ray met an occupied cell.
type Hit struct {
	Col, Row int
	T        float32 // ray parameter at the cell's face (0 when the ray starts inside it)
	Side     Side
	U        float32 // where on the face, 0…1 along the other axis (a texture coordinate)
	Value    float32 // the cell's value
}

// Cast returns the first cell along (x, y) + t·(dx, dy), t ≤ maxT, whose
// value in m (m[row][col]) is above occupied; ok is false if the ray
// leaves the grid or reaches maxT first, starts outside the grid, or has
// no direction. With a unit direction T is the distance in cells. No
// allocation.
func Cast(m mat.Matrix, x, y, dx, dy, occupied, maxT float32) (h Hit, ok bool) {
	rows := len(m)
	if rows == 0 || (dx == 0 && dy == 0) || !(x >= 0 && y >= 0) {
		return Hit{}, false
	}
	cols := len(m[0])
	d := NewDDA(x, y, dx, dy)
	for d.T <= maxT {
		if d.Col < 0 || d.Row < 0 || d.Col >= cols || d.Row >= rows {
			return Hit{}, false
		}
		if v := m[d.Row][d.Col]; v > occupied {
			h = Hit{Col: d.Col, Row: d.Row, T: d.T, Side: d.Side, Value: v}
			switch d.Side {
			case SideX:
				h.U = frac(y + d.T*dy)
			case SideY:
				h.U = frac(x + d.T*dx)
			}
			return h, true
		}
		d.Next()
	}
	return Hit{}, false
}

func frac(v float32) float32 { return v - float32(floor(v)) }
