// The grid pass: particles to grid, pressure solve and grid to particles.

package flip

// toGrid moves the particles' velocities onto the faces, marks the cells
// and keeps a copy of the face velocities for the FLIP update. A cell is
// wall (the ring), liquid where a particle is, and stays liquid while a
// particle is within Stick of it: marking only the cell a particle's
// centre is in would flip a surface cell between liquid and air each time
// a particle sitting on its edge moves a hair, and every flip changes the
// pressure under it, so the surface would never settle.
func (l *Liquid) toGrid() {
	w, h := l.W, l.H
	clear(l.u)
	clear(l.v)
	clear(l.pu)
	clear(l.pv)
	for j := range h {
		for i := range w {
			k := j*w + i
			c := air
			if l.cell[k]&kind == fluid {
				c = wasFluid
			}
			if i == 0 || j == 0 || i == w-1 || j == h-1 {
				c |= solid
			}
			if i > 1 {
				c |= openL
			}
			if i < w-2 {
				c |= openR
			}
			if j > 1 {
				c |= openU
			}
			if j < h-2 {
				c |= openD
			}
			l.cell[k] = c
		}
	}
	stick := l.stick
	for p := range l.X {
		c := l.cellOf(p)
		l.mark(c)
		fx, fy := int32(l.X[p])&255, int32(l.Y[p])&255
		if fx < stick && l.cell[c-1]&wasFluid != 0 {
			l.mark(c - 1)
		} else if fx >= Cell-stick && l.cell[c+1]&wasFluid != 0 {
			l.mark(c + 1)
		}
		if fy < stick && l.cell[c-w]&wasFluid != 0 {
			l.mark(c - w)
		} else if fy >= Cell-stick && l.cell[c+w]&wasFluid != 0 {
			l.mark(c + w)
		}
	}
	const half = Cell / 2
	if l.drift != 0 {
		dens := l.aux[:w*h]
		clear(dens)
		for p := range l.X {
			i, j, a, b, c, d := weights(int32(l.X[p])-half, int32(l.Y[p])-half)
			k := j*w + i
			dens[k] += uint16(a)
			dens[k+1] += uint16(b)
			dens[k+w] += uint16(c)
			dens[k+w+1] += uint16(d)
		}
	}
	// walls keeps every particle a radius inside the ring, so these
	// stencils stay on the grid; pu and pv sum the weights for now (16 bits
	// hold 128 particles' full weight on one face, far beyond any packing
	// separate allows; a caller stacking more only gets clamped speeds)
	uw := w + 1
	u, v, pu, pv := l.u, l.v, l.pu, l.pv
	for p := range l.X {
		x, y := int32(l.X[p]), int32(l.Y[p])
		// u faces sit at (i, j+½)
		i, j, a, b, c, d := weights(x, y-half)
		k := j*uw + i
		vx := vel(l.VX[p])
		u[k] += a * vx
		u[k+1] += b * vx
		u[k+uw] += c * vx
		u[k+uw+1] += d * vx
		pu[k] += int16(a)
		pu[k+1] += int16(b)
		pu[k+uw] += int16(c)
		pu[k+uw+1] += int16(d)
		// v faces sit at (i+½, j)
		i, j, a, b, c, d = weights(x-half, y)
		k = j*w + i
		vy := vel(l.VY[p])
		v[k] += a * vy
		v[k+1] += b * vy
		v[k+w] += c * vy
		v[k+w+1] += d * vy
		pv[k] += int16(a)
		pv[k+1] += int16(b)
		pv[k+w] += int16(c)
		pv[k+w+1] += int16(d)
	}
	// normalise the interior faces and keep the result for the FLIP
	// update; a face touching the wall ring carries no flow, so it is zeroed
	// (store(0) = 0) without a test per face
	for j := range h {
		row := j * uw
		if j == 0 || j == h-1 {
			clear(u[row : row+uw])
			clear(pu[row : row+uw])
			continue
		}
		u[row], u[row+1], u[row+w-1], u[row+w] = 0, 0, 0, 0
		pu[row], pu[row+1], pu[row+w-1], pu[row+w] = 0, 0, 0, 0
		for k := row + 2; k < row+w-1; k++ {
			if s := int32(pu[k]); s > 0 {
				u[k] = norm(u[k], s)
			} else {
				u[k] = 0
			}
			pu[k] = store(u[k])
		}
	}
	for j := 0; j <= h; j++ {
		row := j * w
		if j <= 1 || j >= h-1 {
			clear(v[row : row+w])
			clear(pv[row : row+w])
			continue
		}
		v[row], v[row+w-1] = 0, 0
		pv[row], pv[row+w-1] = 0, 0
		for k := row + 1; k < row+w-1; k++ {
			if s := int32(pv[k]); s > 0 {
				v[k] = norm(v[k], s)
			} else {
				v[k] = 0
			}
			pv[k] = store(v[k])
		}
	}
}

// mark makes cell k liquid unless it is wall.
func (l *Liquid) mark(k int) {
	if l.cell[k]&kind == air {
		l.cell[k] |= fluid
	}
}

// recipSides[s] = 1/n in Q8, n the number of open sides in the side bits
// s (cell byte >> 4).
var recipSides = [16]int32{0, 256, 256, 128, 256, 128, 128, 85, 256, 128, 128, 85, 128, 85, 85, 64}

// solve makes the face velocities divergence-free in fluid cells (Gauss–
// Seidel with over-relaxation). It starts from last step's pressure (warm
// start): a liquid at rest is then already balanced against gravity, and
// a jammed corner, which twenty sweeps from nothing leave a little
// unbalanced, settles too. A cell that is no longer liquid forgets it. The
// pressure is kept in 16 bits, enough for g·depth up to half a cell per
// step (0.02 cell per step² under 25 cells of liquid); beyond, it
// saturates and the warm start merely helps less. Which cells are liquid
// does not change during the solve, so what the sweeps need of a cell
// (open sides, deep) is in its byte, and they skip rows with no liquid.
func (l *Liquid) solve() {
	w, h := l.W, l.H
	cell, pres, aux, u, v := l.cell, l.pres, l.aux, l.u, l.v
	var rows [8]uint32 // bit j: row j has liquid (h ≤ 255)
	for j := 1; j < h-1; j++ {
		for i := 1; i < w-1; i++ {
			k := j*w + i
			cb := cell[k]
			if cb&kind != fluid {
				pres[k] = 0
				continue
			}
			rows[j>>5] |= 1 << (j & 31)
			// deep: all four neighbours liquid
			if cell[k-1]&kind == fluid && cell[k+1]&kind == fluid && cell[k-w]&kind == fluid && cell[k+w]&kind == fluid {
				cb |= deep
				cell[k] = cb
			}
			push(u, v, k, k+j, w, cb, int32(pres[k]))
		}
	}
	drift, rest, over := l.drift, l.rest, l.prm.OverQ8
	for range l.prm.Iterations {
		for j := 1; j < h-1; j++ {
			if rows[j>>5]&(1<<(j&31)) == 0 {
				continue
			}
			for i := 1; i < w-1; i++ {
				k := j*w + i
				cb := cell[k]
				if cb&kind != fluid {
					continue
				}
				ku := k + j // j·(w+1) + i
				div := u[ku+1] - u[ku] + v[k+w] - v[k]
				if drift != 0 {
					c := int32(aux[k]) - rest
					// pull a loose cell together only deep in the liquid (all four
					// neighbours liquid): a surface cell is loose by nature, and so
					// is one against a wall, which particles keep a radius from
					if c > 0 || cb&deep != 0 {
						div -= c * drift >> 8
					}
				}
				p := (-div * over >> 8) * recipSides[cb>>4] >> 8
				pres[k] = int16(clamp(int32(pres[k])+p, -32767, 32767))
				push(u, v, k, ku, w, cb, p)
			}
		}
	}
}

// push applies a pressure impulse p in cell k (left u face ku, cell byte
// cb): out through every side that does not face the wall ring.
func push(u, v []int32, k, ku, w int, cb uint8, p int32) {
	if cb&openL != 0 {
		u[ku] -= p
	}
	if cb&openR != 0 {
		u[ku+1] += p
	}
	if cb&openU != 0 {
		v[k] -= p
	}
	if cb&openD != 0 {
		v[k+w] += p
	}
}

// fromGrid gives each particle the grid's velocity at its position (PIC)
// blended with its own velocity plus the grid's change this step (FLIP).
// FLIP keeps the liquid lively but never loses its noise; a particle
// slower than Calm gets proportionally more PIC, so a liquid coming to
// rest damps out instead of circulating. Only faces with liquid on a side
// count; the particle's own cell is liquid, so its two faces always do.
// (walls keeps every particle a radius inside the ring, so the stencils
// stay on the grid and every cell looked at exists.)
func (l *Liquid) fromGrid() {
	w := l.W
	uw := w + 1
	const half = Cell / 2
	cell, u, v, pu, pv := l.cell, l.u, l.v, l.pu, l.pv
	for p := range l.X {
		vx, vy := vel(l.VX[p]), vel(l.VY[p])
		f := l.prm.FlipQ8
		if l.calm > 0 {
			s := max(vx, -vx, vy, -vy)
			f = f * min(s*l.calm>>16, 256) >> 8
		}
		x, y := int32(l.X[p]), int32(l.Y[p])
		// u face (fi, fj) lies between cells fj·w+fi−1 and fj·w+fi
		i, j, a, b, c, d := weights(x, y-half)
		k, cl := j*uw+i, j*w+i-1
		w0, w1, w2 := cell[cl]&kind == fluid, cell[cl+1]&kind == fluid, cell[cl+2]&kind == fluid
		w3, w4, w5 := cell[cl+w]&kind == fluid, cell[cl+w+1]&kind == fluid, cell[cl+w+2]&kind == fluid
		l.VX[p] = store(blend(vx, f, u, pu, k, k+uw, a, b, c, d, w0 || w1, w1 || w2, w3 || w4, w4 || w5))
		// v face (fi, fj) lies between cells (fj−1)·w+fi and fj·w+fi
		i, j, a, b, c, d = weights(x-half, y)
		k, ca := j*w+i, (j-1)*w+i
		w0, w1 = cell[ca]&kind == fluid, cell[ca+1]&kind == fluid
		w3, w4 = cell[ca+w]&kind == fluid, cell[ca+w+1]&kind == fluid
		w2, w5 = cell[ca+2*w]&kind == fluid, cell[ca+2*w+1]&kind == fluid
		l.VY[p] = store(blend(vy, f, v, pv, k, k+w, a, b, c, d, w0 || w3, w1 || w4, w3 || w2, w4 || w5))
	}
}

// blend is one velocity component of fromGrid: the PIC value and the FLIP
// change, each a weighted mean over the valid faces of the 2×2 stencil
// (faces k, k+1 and below them k2, k2+1, weights a, b, c, d). No closure:
// TinyGo puts a closure's captured sums on the heap.
func blend(vp, f int32, g []int32, pg []int16, k, k2 int, a, b, c, d int32, ok0, ok1, ok2, ok3 bool) int32 {
	var sw, pic, corr int32
	if a != 0 && ok0 {
		gk := g[k]
		sw, pic, corr = sw+a, pic+a*gk, corr+a*(gk-vel(pg[k]))
	}
	if b != 0 && ok1 {
		gk := g[k+1]
		sw, pic, corr = sw+b, pic+b*gk, corr+b*(gk-vel(pg[k+1]))
	}
	if c != 0 && ok2 {
		gk := g[k2]
		sw, pic, corr = sw+c, pic+c*gk, corr+c*(gk-vel(pg[k2]))
	}
	if d != 0 && ok3 {
		gk := g[k2+1]
		sw, pic, corr = sw+d, pic+d*gk, corr+d*(gk-vel(pg[k2+1]))
	}
	pic = div(pic, sw) // sw ≤ 256
	corr = div(corr, sw)
	return clamp(((256-f)*pic+f*(vp+corr))>>8, -One, One)
}
