// Package flip is a 2D liquid: particles that carry the liquid's
// velocity, moved over a coarse staggered (MAC) grid where the velocity
// field is made divergence-free each step (PIC/FLIP, after Zhu & Bridson
// 2005 and Müller's "FLIP water" notes). The liquid keeps momentum
// (sloshes, waves travel and reflect, splashes), its particle count never
// changes, and at rest its surface lies perpendicular to gravity.
//
// Integer only, for cores without an FPU (RP2040). The arithmetic is int32:
// velocities, gravity and parameters in 1/65536 of a cell (One), transfer
// weights in 1/256. Storage is small, for a badge with tens of kilobytes
// free: particle positions in 1/256 of a cell (Cell) and velocities in
// 1/16384 of a cell per step (VOne), 16 bits each; per grid face a 32-bit
// velocity and a 16-bit copy; per cell a byte and two 16-bit words. New
// allocates Size(w, h, n) bytes on 32-bit TinyGo: 21,408 for 32×24 cells
// and 700 particles, 16,400 for 28×21 and 524. One Step is one time step;
// velocities are in cells per step and gravity in cells per step². No
// allocation after New.
package flip

import (
	"errors"
	"unsafe"
)

// One is one cell (or one cell per step) in the arithmetic, gravity and
// Params: Q16.
const One = 1 << 16

// Cell is one cell in particle positions (X, Y): Q8.
const Cell = 1 << 8

// VOne is one cell per step in particle velocities (VX, VY): Q14.
const VOne = 1 << 14

// ErrParams reports a size New cannot run.
var ErrParams = errors.New("flip: invalid parameters")

// Params tune the solver. DefaultParams suits the badge.
type Params struct {
	Iterations int   // Gauss–Seidel sweeps of the incompressibility solve
	Separate   int   // passes pushing overlapping particles apart
	FlipQ8     int32 // FLIP share of the velocity update, /256 (the rest is PIC)
	OverQ8     int32 // over-relaxation of the solve, /256
	MaxV       int32 // speed limit, Q16 cells per step (keeps a particle within a cell per step)
	Calm       int32 // below this speed (Q16 cells per step) FLIP fades into PIC; 0 = never
	RestQ8     int32 // a particle slower than RestQ8/256 of gravity's pull per step does not move; 0 = always moves
	HoldQ8     int32 // a still particle keeps HoldQ8/256 per step of a velocity against its last move (see advect); 256 = all
	Stick      int32 // a liquid cell stays liquid while a particle is this close to it (Q16 cells; see toGrid)
	DriftQ8    int32 // outflow from cells packed denser than Reset packs them, /256 of a cell per step per rest density; 0 = off
	Radius     int32 // particle radius, Q16 cells
}

// DefaultParams returns the default Params: 20 sweeps, 2 separation passes, 90 % FLIP fading into
// PIC below 1/16 cell per step, particles at rest below 0.8 of a step's
// gravity, a still particle keeping 7/8 per step of a push back against
// its last move, liquid cells sticky within 3/16 cell, drift 1/4, over-
// relaxation 1.9, particle radius 0.3 cell, speed limit 0.8 cell per step.
// Tuned for gravity of 0.01–0.02 cell per step² (GX, GY up to 1311): for
// faster motion take more steps per frame rather than stronger gravity
// (at 0.035 a still surface flickers again).
func DefaultParams() Params {
	return Params{Iterations: 20, Separate: 2, FlipQ8: 230, OverQ8: 486, MaxV: One * 8 / 10, Calm: One / 16, RestQ8: 200, HoldQ8: 224, Stick: One * 3 / 16, DriftQ8: 64, Radius: One * 3 / 10}
}

// Cell bytes: the type in the low bits, and whether the cell was liquid
// last step (see toGrid).
const (
	air uint8 = iota
	fluid
	solid

	kind     = 3      // mask of the type
	wasFluid = 1 << 2 // the cell was liquid last step
	deep     = 1 << 3 // liquid with liquid on all four sides (set by solve)
	openL    = 1 << 4 // the left side does not face the wall ring
	openR    = 1 << 5
	openU    = 1 << 6
	openD    = 1 << 7
)

// Liquid is a box of W×H cells (the outer ring is wall) holding len(X)
// particles. X, Y are the particles' positions (1/Cell of a cell), VX, VY
// their velocities (1/VOne of a cell per step); GX, GY is gravity (Q16
// cells per step², see DefaultParams for the range), which may point
// anywhere — an accelerometer's in-plane reading scaled to it. The caller
// may move particles (they are kept inside the walls) and set gravity
// between steps.
type Liquid struct {
	prm    Params // fixed at New
	W, H   int
	X, Y   []uint16
	VX, VY []int16
	GX, GY int32

	u, v   []int32  // face velocities (Q16): u at (i, j+½) on (W+1)×H, v at (i+½, j) on W×(H+1)
	pu, pv []int16  // during the transfer its weight sums (Q8), then the face velocities before the solve (Q14)
	cell   []uint8  // air, fluid or solid; wasFluid, deep and the open sides
	aux    []uint16 // particles around each cell centre (Q8 weights) for the solve; then the buckets' start for separate
	pres   []int16  // pressure impulse per cell (Q16), kept between steps (warm start), saturating
	order  []uint16 // particles bucketed by cell for separate
	last   []uint8  // direction bits (movedR…) of each particle's last move (see advect)
	lastGX int32    // gravity when last was last cleared (see advect)
	lastGY int32
	rest   int32 // aux of a cell packed as Reset packs it
	drift  int32 // outflow (Q16) per rest density of excess, ×256
	r      int32 // particle radius, Q8
	stick  int32 // Params.Stick, Q8
	calm   int32 // 2²⁴/Calm, 0 when Calm is 0
}

// Size is the number of bytes New allocates for a w×h box of n
// particles: the Liquid and its arrays (11 bytes per particle, 6 per grid
// face, 5 per cell), each of the 14 allocations rounded up to 16 bytes as
// TinyGo's heap rounds them. On 32-bit TinyGo that is exactly what New
// takes (21,408 at 32×24 with 700 particles); a 64-bit Go heap rounds
// differently.
func Size(w, h, n int) int {
	f, g, c := (w+1)*h, w*(h+1), w*h
	return block(int(unsafe.Sizeof(Liquid{}))) + 5*block(2*n) + block(n) +
		block(4*f) + block(2*f) + block(4*g) + block(2*g) + block(c) + block(2*c+2) + block(2*c)
}

// block is n bytes rounded up to TinyGo's 16-byte heap blocks.
func block(n int) int { return (n + 15) &^ 15 }

// New makes a w×h-cell box (3 ≤ w, h ≤ 255; the border is wall) holding n
// particles (1 ≤ n ≤ 65535) at rest on the floor (see Reset). It is the
// only call that allocates: Size(w, h, n) bytes, the Liquid and its arrays.
func New(w, h, n int, p Params) (*Liquid, error) {
	if w < 3 || h < 3 || w > 255 || h > 255 || n < 1 || n > 65535 || p.Iterations < 0 || p.Separate < 0 ||
		p.Radius < One/8 || p.Radius >= One/2 || p.MaxV <= 0 || p.MaxV > One ||
		p.FlipQ8 < 0 || p.FlipQ8 > 256 || p.OverQ8 < 0 || p.OverQ8 > 512 ||
		(p.Calm != 0 && (p.Calm < One/64 || p.Calm > One)) || p.RestQ8 < 0 || p.RestQ8 > 1024 ||
		p.HoldQ8 < 0 || p.HoldQ8 > 256 ||
		p.Stick < 0 || p.Stick > One/2 || p.DriftQ8 < 0 || p.DriftQ8 > 1024 {
		return nil, ErrParams
	}
	l := &Liquid{prm: p, W: w, H: h, r: p.Radius >> 8, stick: p.Stick >> 8}
	l.X, l.Y = make([]uint16, n), make([]uint16, n)
	l.VX, l.VY = make([]int16, n), make([]int16, n)
	l.order, l.last = make([]uint16, n), make([]uint8, n)
	l.u, l.pu = make([]int32, (w+1)*h), make([]int16, (w+1)*h)
	l.v, l.pv = make([]int32, w*(h+1)), make([]int16, w*(h+1))
	l.cell, l.aux, l.pres = make([]uint8, w*h), make([]uint16, w*h+1), make([]int16, w*h)
	if p.Calm > 0 {
		l.calm = (1 << 24) / p.Calm
	}
	if p.DriftQ8 > 0 {
		// hexagonal packing 2.2 radii apart (the radius as positions hold
		// it, as Reset packs): 1/(d²·√3/2) particles per cell
		d := int64(l.r) << 8 * 22 / 10 // Q16
		l.rest = int32(int64(256) << 32 / (d * d * 866 / 1000))
		l.drift = One * p.DriftQ8 / l.rest
	}
	l.Reset()
	return l, nil
}

// Reset puts every particle back at rest in rows from the floor (+y) up,
// hexagonally packed 2.2 radii apart (about how a shaken liquid settles,
// so the level does not change once it has been thrown around).
func (l *Liquid) Reset() {
	r := l.r
	d := 2 * r * 11 / 10
	lo, hiX, hiY := Cell+r, int32(l.W-1)*Cell-r, int32(l.H-1)*Cell-r
	x, y, row := lo, hiY, 0
	for i := range l.X {
		l.X[i], l.Y[i], l.VX[i], l.VY[i] = uint16(x), uint16(y), 0, 0
		x += d
		if x > hiX {
			row++
			x = lo + int32(row&1)*d/2
			y -= d * 87 / 100 // hexagonal rows
			if y < lo {
				y = lo
			}
		}
	}
	clear(l.last)
	clear(l.cell)
	clear(l.pres)
}

// Step advances the liquid one time step: particle velocities go to the
// grid, gravity is added there, the grid is made divergence-free, the
// particles take the result back (PIC/FLIP) and move with it, then
// overlapping particles are pushed apart and kept inside the walls.
// Gravity is balanced by the solve before anything moves, so a liquid at
// rest stays at rest.
func (l *Liquid) Step() {
	l.walls() // particles the caller moved
	l.toGrid()
	l.gravity()
	l.solve()
	l.fromGrid()
	l.advect()
	if l.prm.Separate > 0 {
		l.bucket()
		for range l.prm.Separate {
			l.separate()
		}
	}
	l.walls()
}

// wet reports whether cell k is liquid.
func (l *Liquid) wet(k int) bool { return l.cell[k]&kind == fluid }

// gravity adds GX, GY to every face next to liquid, except those touching
// the wall ring (after the copy the FLIP update compares against, so the
// particles feel it).
func (l *Liquid) gravity() {
	w, h := l.W, l.H
	uw := w + 1
	for j := 1; j < h-1; j++ {
		for i := 2; i < w-1; i++ {
			if c := j*w + i; l.wet(c-1) || l.wet(c) {
				l.u[j*uw+i] += l.GX
			}
		}
	}
	for j := 2; j < h-1; j++ {
		for i := 1; i < w-1; i++ {
			if c := j*w + i; l.wet(c-w) || l.wet(c) {
				l.v[c] += l.GY
			}
		}
	}
}

// Direction bits of a particle's last move.
const (
	movedR uint8 = 1 << iota
	movedL
	movedD
	movedU
)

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

// Raster counts the particles over a w×h raster covering the whole box
// (wall ring included), saturating at 255: dst[y*w+x] is how many
// particles sit in that pixel. It is how a display draws the liquid at any
// pixel size; dst must hold w*h bytes.
func (l *Liquid) Raster(dst []uint8, w, h int) {
	dst = dst[:w*h]
	clear(dst)
	// pixels per cell in Q8, so x·w/W needs no divide per particle:
	// (position, 1/256 cell)·(Q8 scale) >> 16 is a pixel
	sx, sy := int32(w<<8/l.W), int32(h<<8/l.H)
	for i := range l.X {
		px := int(int32(l.X[i]) * sx >> 16)
		py := int(int32(l.Y[i]) * sy >> 16)
		if px >= w || py >= h {
			continue
		}
		if k := py*w + px; dst[k] < 255 {
			dst[k]++
		}
	}
}
