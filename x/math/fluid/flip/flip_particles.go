// Particle dynamics: advection, walls, bucket, separation, fixed-point helpers and cell weights.

package flip

// advect moves every particle by its velocity (limited to MaxV), except
// one slower than RestQ8/256 of what gravity adds per step. A still liquid
// has to stay exactly still; what the grid leaves under it (surface cells
// changing hands) is a fraction of gravity's pull, so the bar scales with
// it. A tilt leaves gravity unbalanced and moves the liquid within a few
// steps.
//
// A stopped particle keeps only HoldQ8/256 per step of a velocity that
// points back against its last move. A lone surface particle on a cell
// edge otherwise rocks for ever under steady gravity: it creeps across the
// edge, the cells change hands, the push reverses, its speed builds up
// past the bar while it stands, and it creeps back. Each time gravity has
// turned by more than 1/128 of its strength (about 0.45°) the last moves
// are forgotten, so tilting the other way is not damped. Smooth the
// accelerometer below that: noise above it keeps forgetting them (and
// moves the liquid by itself anyway).
func (l *Liquid) advect() {
	gx, gy := max(l.GX, -l.GX), max(l.GY, -l.GY)
	g := max(gx, gy) + min(gx, gy)*3/8 // |g| within 7 %, no square root
	if dx, dy := l.GX-l.lastGX, l.GY-l.lastGY; max(dx, -dx, dy, -dy) > g>>7 {
		clear(l.last)
		l.lastGX, l.lastGY = l.GX, l.GY
	}
	m, rest, hold := l.prm.MaxV, g*l.prm.RestQ8>>8, l.prm.HoldQ8
	for i := range l.X {
		vx, vy := clamp(vel(l.VX[i]), -m, m), clamp(vel(l.VY[i]), -m, m)
		if max(vx, -vx, vy, -vy) < rest {
			d := l.last[i]
			if (vx > 0 && d&movedL != 0) || (vx < 0 && d&movedR != 0) {
				vx = vx * hold / 256
			}
			if (vy > 0 && d&movedU != 0) || (vy < 0 && d&movedD != 0) {
				vy = vy * hold / 256
			}
			l.VX[i], l.VY[i] = store(vx), store(vy)
			continue
		}
		l.VX[i], l.VY[i] = store(vx), store(vy)
		// move by the velocity rounded to a position unit (1/256 cell)
		l.X[i] = uint16(int32(l.X[i]) + (vx+128)>>8)
		l.Y[i] = uint16(int32(l.Y[i]) + (vy+128)>>8)
		var d uint8
		if vx > 0 {
			d = movedR
		} else if vx < 0 {
			d = movedL
		}
		if vy > 0 {
			d |= movedD
		} else if vy < 0 {
			d |= movedU
		}
		l.last[i] = d
	}
}

// vel is a stored velocity (Q14) in the arithmetic's Q16.
func vel(v int16) int32 { return int32(v) << 2 }

// store is a Q16 velocity (|v| ≤ One) rounded to the stored Q14.
func store(v int32) int16 { return int16((v + 2) >> 2) }

func clamp(v, lo, hi int32) int32 { return min(max(v, lo), hi) }

// isqrt is ⌊√x⌋ for x < 2¹⁶ (digit by digit, no divide): a pair's d² is
// under (2 radii)², below 2¹⁵.
func isqrt(x int32) int32 {
	var r int32
	for b := int32(1) << 14; b != 0; b >>= 2 {
		if x >= r+b {
			x -= r + b
			r = r>>1 + b
		} else {
			r >>= 1
		}
	}
	return r
}

// walls keeps every particle inside the box, stopping its motion into the
// wall it touched.
func (l *Liquid) walls() {
	r := l.r
	lo, hiX, hiY := Cell+r, int32(l.W-1)*Cell-r, int32(l.H-1)*Cell-r
	for i := range l.X {
		if x := int32(l.X[i]); x < lo {
			l.X[i] = uint16(lo)
			l.VX[i] = max(l.VX[i], 0)
		} else if x > hiX {
			l.X[i] = uint16(hiX)
			l.VX[i] = min(l.VX[i], 0)
		}
		if y := int32(l.Y[i]); y < lo {
			l.Y[i] = uint16(lo)
			l.VY[i] = max(l.VY[i], 0)
		} else if y > hiY {
			l.Y[i] = uint16(hiY)
			l.VY[i] = min(l.VY[i], 0)
		}
	}
}

// bucket sorts the particles by cell (counting sort into order, with
// start[c]..start[c+1] the particles of cell c, start in aux) for
// separate.
func (l *Liquid) bucket() {
	n := l.W * l.H
	start := l.aux
	clear(start)
	for i := range l.X {
		start[l.cellOf(i)+1]++
	}
	for c := 1; c <= n; c++ {
		start[c] += start[c-1]
	}
	// fill using start[c] as a cursor, then shift it back
	for i := range l.X {
		c := l.cellOf(i)
		l.order[start[c]] = uint16(i)
		start[c]++
	}
	copy(start[1:], start[:n])
	start[0] = 0
}

// separate pushes apart every pair of particles closer than two radii d₀,
// each by half the overlap (d₀ − d) along the line between them. One cell
// is at least two radii, so a pair is in the same cell or in neighbouring
// ones: each cell is matched with itself and with the four neighbours
// after it (right, and the three below), which visits every pair once.
// The buckets are from the start of the pass sequence; the pushes are too
// small to matter in between. A particle's position stays in registers
// while it meets its neighbours (wrapped to 16 bits after each push, as
// the store would).
func (l *Liquid) separate() {
	w, h := l.W, l.H
	start, order, X, Y := l.aux, l.order, l.X, l.Y
	for cy := range h {
		for cx := range w {
			c := cy*w + cx
			a0, a1 := int(start[c]), int(start[c+1])
			for a := a0; a < a1; a++ {
				i := order[a]
				x, y := int32(X[i]), int32(Y[i])
				x, y = l.meet(x, y, order[a+1:a1])
				if cx+1 < w {
					x, y = l.meet(x, y, order[start[c+1]:start[c+2]])
				}
				if cy+1 < h {
					if cx > 0 {
						x, y = l.meet(x, y, order[start[c+w-1]:start[c+w]])
					}
					x, y = l.meet(x, y, order[start[c+w]:start[c+w+1]])
					if cx+1 < w {
						x, y = l.meet(x, y, order[start[c+w+1]:start[c+w+2]])
					}
				}
				X[i], Y[i] = uint16(x), uint16(y)
			}
		}
	}
}

// meet pushes the particle at (x, y) and each particle in js apart where
// they overlap and returns its new position. Only overlapping pairs (none
// in a liquid packed at rest) cost a square root and a divide.
func (l *Liquid) meet(x, y int32, js []uint16) (int32, int32) {
	d0 := 2 * l.r
	X, Y := l.X, l.Y
	for _, j := range js {
		xj, yj := int32(X[j]), int32(Y[j])
		dx, dy := xj-x, yj-y
		if dx >= d0 || dx <= -d0 || dy >= d0 || dy <= -d0 {
			continue
		}
		d2 := dx*dx + dy*dy
		if d2 >= d0*d0 {
			continue
		}
		var px, py int32
		if d2 == 0 { // on top of each other: split along x
			px = d0 / 2
		} else {
			d := isqrt(d2)
			px, py = half(dx*(d0-d), d), half(dy*(d0-d), d)
		}
		x, y = int32(uint16(x-px)), int32(uint16(y-py))
		X[j], Y[j] = uint16(xj+px), uint16(yj+py)
	}
	return x, y
}

// half is a/(2b) rounded to the nearest position unit (b > 0). Truncated,
// a push falls short of a whole-unit move by one unit, and a particle
// pressed into its neighbour wobbles by that unit for ever.
func half(a, b int32) int32 {
	if a < 0 {
		return -div(-a+b, 2*b)
	}
	return div(a+b, 2*b)
}

// norm is v/s for a face's weight sum s ≥ 1: div below divMax (four
// particles' full weight; a packed liquid gives 650–900), / above.
func norm(v, s int32) int32 {
	if s < divMax {
		return div(v, s)
	}
	return v / s
}

func (l *Liquid) cellOf(i int) int {
	cx := min(int(l.X[i]>>8), l.W-1)
	cy := min(int(l.Y[i]>>8), l.H-1)
	return cy*l.W + cx
}

// weights splits a position (1/256 cell) into its cell and the four
// bilinear weights (Q8, summing to 256).
func weights(x, y int32) (i, j int, w00, w10, w01, w11 int32) {
	i, j = int(x>>8), int(y>>8)
	fx, fy := x&255, y&255
	w00 = (256 - fx) * (256 - fy) >> 8
	w10 = fx * (256 - fy) >> 8
	w01 = (256 - fx) * fy >> 8
	w11 = fx * fy >> 8
	return
}
