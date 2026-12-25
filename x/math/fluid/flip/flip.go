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
