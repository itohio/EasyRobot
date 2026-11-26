package demo

// Scene 4, Boids (ux/PANEL-DEMO.md): BoidCount boids flock on the content
// area, x 0–399, y 30–281, with Reynolds' three rules (separation, alignment,
// cohesion) on a torus: leaving one edge, a boid comes back at the opposite
// one. Each is a filled triangle 9 px long pointing along its velocity with a
// 2 px dot at the head, and a 1 px dot at each of its two earlier positions.
//
// Integer maths only (1/16 px, an octagonal speed norm and one integer square
// root for the heading): no float on the board, deterministic everywhere, and
// nothing allocates after the Renderer exists. EasyRobot's x/math/swarm/boids
// was not used: it bounces off walls inside a box of at most 256 cells where
// this scene wraps over 400×252 px, and it has no hard minimum distance.
const (
	BoidCount = 14
	// BoidMinDist is the distance in px the push-apart pass keeps between boids.
	// From any state the flock reaches on its own (the seed, for 600 steps) no
	// two are closer after a step; from a hard clump, all fourteen inside a pixel,
	// one step leaves the closest pair at 8.1 px and a second reaches 10.
	BoidMinDist = 10

	boidFix   = 16               // position units per px
	boidW     = 400 * boidFix    // field width in position units
	boidH     = 252 * boidFix    // field height (y 30–281)
	boidY0    = 30               // field top on the glass
	boidR     = 100 * boidFix    // neighbour radius
	boidSep   = 30 * boidFix     // closer than this, a neighbour pushes away
	boidVMin  = 11 * boidFix     // speed limits per step, octagonal norm
	boidVMax  = 14 * boidFix     //
	boidSeed  = 0x2545F491       // fixed: the goldens depend on it
	boidLen   = 9                // triangle length, px
	boidHalfW = 7                // triangle base width in half px (3.5 px each side)
	boidDot   = 11 * boidFix / 2 // dot centre ahead of the boid, 5.5 px
	boidHist  = 4                // frames kept: now, the old plane, and their trails
)

type boid struct{ x, y, vx, vy int32 } // position and velocity, 1/16 px

// Boids is the flock and its last few frames.
type Boids struct {
	n     int
	ring  [boidHist][BoidCount]boid
	h     int // ring slot of the current frame
	steps int
	rng   uint32
}

// frame is the flock k steps back.
func (b *Boids) frame(k int) *[BoidCount]boid { return &b.ring[(b.h-k)&(boidHist-1)] }

// Steps is how many steps the flock has run since Reset.
func (b *Boids) Steps() int { return b.steps }

func (b *Boids) rand() uint32 {
	b.rng ^= b.rng << 13
	b.rng ^= b.rng >> 17
	b.rng ^= b.rng << 5
	return b.rng
}

// Reset puts the flock at its fixed start: one boid in each cell of a 7×2
// grid, jittered, with a random heading at speed between the limits. The
// history is the flock's own path run backwards, so the first frame has its
// trails.
func (b *Boids) Reset() {
	b.n, b.h, b.steps, b.rng = BoidCount, 0, 0, boidSeed
	const cols, rows = 7, 2
	cur := b.frame(0)
	for i := range BoidCount {
		cx := int32(i%cols)*boidW/cols + boidW/cols/2
		cy := int32(i/cols)*boidH/rows + boidH/rows/2
		x := cx + int32(b.rand()%(40*boidFix)) - 20*boidFix
		y := cy + int32(b.rand()%(80*boidFix)) - 40*boidFix
		vx := int32(b.rand()%(2*boidVMax)) - boidVMax
		vy := int32(b.rand()%(2*boidVMax)) - boidVMax
		vx, vy = limitSpeed(vx, vy, boidVMin, 0)
		cur[i] = boid{wrap(x, boidW), wrap(y, boidH), vx, vy}
	}
	for k := 1; k < boidHist; k++ {
		for i := range BoidCount {
			c := cur[i]
			b.frame(k)[i] = boid{wrap(c.x-c.vx*int32(k), boidW), wrap(c.y-c.vy*int32(k), boidH), c.vx, c.vy}
		}
	}
}

// wrap puts v in 0…size-1.
func wrap(v, size int32) int32 {
	v %= size
	if v < 0 {
		v += size
	}
	return v
}

// near is the signed shortest offset d on a torus of this size.
func near(d, size int32) int32 {
	if d > size/2 {
		return d - size
	}
	if d < -size/2 {
		return d + size
	}
	return d
}

func abs32(v int32) int32 {
	if v < 0 {
		return -v
	}
	return v
}

// limitSpeed keeps the speed between lo and hi in the octagonal norm
// max + 3/8·min; a zero velocity becomes (lo, 0).
func limitSpeed(vx, vy, lo, hi int32) (int32, int32) {
	if hi == 0 {
		hi = boidVMax
	}
	ax, ay := abs32(vx), abs32(vy)
	mag := max(ax, ay) + min(ax, ay)>>2 + min(ax, ay)>>3
	switch {
	case mag == 0:
		return lo, 0
	case mag > hi:
		return vx * hi / mag, vy * hi / mag
	case mag < lo:
		return vx * lo / mag, vy * lo / mag
	}
	return vx, vy
}

// Step runs the flock one step: every boid steers from the others as they
// were, all move and wrap, then any pair still closer than BoidMinDist is
// pushed apart along the line between them.
func (b *Boids) Step() {
	cur := b.frame(0)
	next := &b.ring[(b.h+1)&(boidHist-1)]
	const r16 = boidR / 16
	for i := range b.n {
		var cnt, sx, sy, svx, svy, px, py int32
		for j := range b.n {
			if j == i {
				continue
			}
			dx, dy := near(cur[j].x-cur[i].x, boidW), near(cur[j].y-cur[i].y, boidH)
			if abs32(dx) > boidR || abs32(dy) > boidR || (dx/16)*(dx/16)+(dy/16)*(dy/16) > r16*r16 {
				continue
			}
			cnt++
			sx += dx
			sy += dy
			svx += cur[j].vx
			svy += cur[j].vy
			if dx*dx/256+dy*dy/256 < boidSep*boidSep/256 {
				px -= dx
				py -= dy
			}
		}
		vx, vy := cur[i].vx, cur[i].vy
		if cnt > 0 {
			vx += (svx/cnt - vx) / 4 // alignment
			vy += (svy/cnt - vy) / 4
			vx += sx / cnt / 16 // cohesion: towards the neighbours' centre
			vy += sy / cnt / 16
		}
		vx += px / 4 // separation
		vy += py / 4
		vx, vy = limitSpeed(vx, vy, boidVMin, boidVMax)
		next[i] = boid{wrap(cur[i].x+vx, boidW), wrap(cur[i].y+vy, boidH), vx, vy}
	}
	const minD = BoidMinDist*boidFix + 2 // a hair over, so rounding never shows it under
	for range 3 {                        // a push can crowd a third boid: a few passes settle a clump
		for i := range b.n {
			for j := i + 1; j < b.n; j++ {
				dx, dy := near(next[j].x-next[i].x, boidW), near(next[j].y-next[i].y, boidH)
				if abs32(dx) >= minD || abs32(dy) >= minD || dx*dx/256+dy*dy/256 >= minD*minD/256 {
					continue
				}
				d := isqrt(dx*dx/256+dy*dy/256) * 16 // sqrt(dx²+dy²) in position units
				if d == 0 {
					dx, dy, d = 1, 0, 1
				}
				push := (minD - d + 1) / 2 // each moves half of what is missing, rounded up
				ux, uy := dx*push/d, dy*push/d
				next[i].x, next[i].y = wrap(next[i].x-ux, boidW), wrap(next[i].y-uy, boidH)
				next[j].x, next[j].y = wrap(next[j].x+ux, boidW), wrap(next[j].y+uy, boidH)
			}
		}
	}
	b.h = (b.h + 1) & (boidHist - 1)
	b.steps++
}

// isqrt is the integer square root.
func isqrt(v int32) int32 {
	if v <= 0 {
		return 0
	}
	x := int32(1) << ((bitLen(v) + 1) / 2)
	for {
		y := (x + v/x) / 2
		if y >= x {
			return x
		}
		x = y
	}
}

func bitLen(v int32) uint {
	n := uint(0)
	for ; v != 0; v >>= 1 {
		n++
	}
	return n
}

// drawBoids draws the flock the band shows: the current frame, or with r.old
// the one before. Trails are the two frames behind it.
func (r *Renderer) drawBoids() {
	r.drawFurniture("Boids", SceneBoids, footerWord)
	k := 0
	if r.old {
		k = 1
	}
	b := &r.boids
	f0, f1, f2 := b.frame(k), b.frame(k+1), b.frame(k+2)
	for i := range b.n {
		r.plot(f1[i].x/boidFix, f1[i].y/boidFix)
		r.plot(f2[i].x/boidFix, f2[i].y/boidFix)
	}
	for i := range b.n {
		r.drawBoid(f0[i])
	}
}

// plot blackens one field pixel (x 0–399, y of the field), wrapped, when the
// band holds its row.
func (r *Renderer) plot(x, y int32) {
	x, y = wrap(x, boidW/boidFix), wrap(y, boidH/boidFix)+boidY0
	if int(y) >= r.y0 && int(y) < r.y0+bandRows {
		_ = r.band.FillRectangle(int16(x), int16(y), 1, 1, black)
	}
}

// drawBoid draws the triangle and the dot of one boid. A pixel is inside the
// triangle when its centre is: with a the offset along the heading and l the
// offset across it (both in 1/256 px), −L/2 ≤ a ≤ L/2 and
// |l| ≤ (W/2)·(L/2 − a)/L.
func (r *Renderer) drawBoid(c boid) {
	d := isqrt(c.vx*c.vx + c.vy*c.vy)
	if d == 0 {
		return
	}
	ux, uy := c.vx*256/d, c.vy*256/d // the heading, 256 = 1
	ax, ay := floorDiv(c.x, boidFix), floorDiv(c.y, boidFix)
	const half = boidLen * 256 / 2
	for oy := int32(-9); oy <= 9; oy++ {
		for ox := int32(-9); ox <= 9; ox++ {
			px, py := ((ax+ox)*256 + 128 - c.x*16), ((ay+oy)*256 + 128 - c.y*16)
			a := (px*ux + py*uy) >> 8
			l := (py*ux - px*uy) >> 8
			if a < -half || a > half || abs32(l)*2*boidLen > boidHalfW*(half-a) {
				continue
			}
			r.plot(ax+ox, ay+oy)
		}
	}
	hx, hy := c.x+ux*boidDot/256, c.y+uy*boidDot/256 // the dot's centre
	tx, ty := floorDiv(hx+boidFix/2, boidFix)-1, floorDiv(hy+boidFix/2, boidFix)-1
	r.plot(tx, ty)
	r.plot(tx+1, ty)
	r.plot(tx, ty+1)
	r.plot(tx+1, ty+1)
}

// floorDiv is a/b rounded towards −∞ (b > 0).
func floorDiv(a, b int32) int32 {
	q := a / b
	if a%b < 0 {
		q--
	}
	return q
}
