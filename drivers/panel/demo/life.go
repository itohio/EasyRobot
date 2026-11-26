package demo

import "math/bits"

// Scene 5, Life (ux/PANEL-DEMO.md): Conway's Life on a 100×63 field of 4×4 px
// cells over x 0–399, y 30–281, a live cell a filled block and a dead one
// white. The field is bounded: cells outside it are dead. Three bit-planes
// hold it, the generation on the glass, the one before it (the panel's old
// plane for a partial update) and the one before that (to see a period-2
// repeat); a step writes the oldest and the roles rotate, so nothing allocates.
const (
	LifeCols = 100
	LifeRows = 63
	lifeCell = 4
	lifeX0   = 0
	lifeY0   = 30
	lifeWord = (LifeCols + 31) / 32
)

// The seeds, in the order they come on successive visits.
const (
	SeedSoup = iota
	SeedGun
	SeedRPentomino
	SeedAcorn
	Seeds
)

// lifeStepMs is the time between two generations (and flock steps: stepMs).
const lifeStepMs = 330

// The soup: soupPercent of the cells live, drawn by a xorshift32 from a fixed
// seed (no global state, nothing allocated), cell by cell, row by row from the
// top. The seed was picked so that the count is 1,885 of 6,300 (29.9 %) and the
// field is alive on all four edges; every run is the same soup.
const (
	soupSeed    = 0xA5A5A5A5
	soupPercent = 30
)

type seed struct {
	name   string // in the title band, after "Life: "
	title  string
	x0, y0 int // top left of the pattern in the field
	rows   []string
	soup   bool // a random soup, not a pattern at x0, y0
}

var seeds = [Seeds]seed{
	SeedSoup: {name: "Soup", title: "Life: Soup", soup: true},
	SeedGun: {"Glider gun", "Life: Glider gun", 4, 4, []string{
		"........................O...........",
		"......................O.O...........",
		"............OO......OO............OO",
		"...........O...O....OO............OO",
		"OO........O.....O...OO..............",
		"OO........O...O.OO....O.O...........",
		"..........O.....O.......O...........",
		"...........O...O....................",
		"............OO......................",
	}, false},
	SeedRPentomino: {"R-pentomino", "Life: R-pentomino", 49, 30, []string{
		".OO",
		"OO.",
		".O.",
	}, false},
	SeedAcorn: {"Acorn", "Life: Acorn", 47, 30, []string{
		".O.....",
		"...O...",
		"OO..OOO",
	}, false},
}

type plane [LifeRows][lifeWord]uint32

// Life is the field and its history. The zero value is an empty field with
// no seed; Load puts one on it.
type Life struct {
	p     [3]plane
	cur   int  // the plane holding the generation on the glass
	gen   int  // generations since the seed
	still bool // the last step repeated the generation before it, or the one before that
	seed  int  // the seed on the field
	visit int  // how many times SetScene entered the scene: picks the next seed
}

// clear empties the field and the history.
func (l *Life) clear() {
	l.p = [3]plane{}
	l.cur, l.gen, l.still = 0, 0, false
}

// set makes cell (x, y) live in the current generation.
func (l *Life) set(x, y int) { l.p[l.cur][y][x/32] |= 1 << (x % 32) }

// Load puts seed s on an empty field as generation 0.
func (l *Life) Load(s int) {
	l.clear()
	l.seed = s
	sd := &seeds[s]
	if sd.soup {
		r := uint32(soupSeed)
		for y := range LifeRows {
			for x := range LifeCols {
				r ^= r << 13
				r ^= r >> 17
				r ^= r << 5
				if r%100 < soupPercent {
					l.set(x, y)
				}
			}
		}
		return
	}
	for dy, row := range sd.rows {
		for dx := range len(row) {
			if row[dx] == 'O' {
				l.set(sd.x0+dx, sd.y0+dy)
			}
		}
	}
}

// Name is the loaded seed's name.
func (l *Life) Name() string { return seeds[l.seed].name }

// Gen is how many generations the field has run since the seed.
func (l *Life) Gen() int { return l.gen }

// Still reports that the last step left the field as it was one or two
// generations before: still, or an oscillator of period 1 or 2. The scene
// ends early on it.
func (l *Life) Still() bool { return l.still }

// Population counts the live cells.
func (l *Life) Population() int {
	n := 0
	for y := range l.p[l.cur] {
		for _, w := range l.p[l.cur][y] {
			n += bits.OnesCount32(w)
		}
	}
	return n
}

// alive reports cell (x, y) of the current generation, or of the one before
// when old is set.
func (l *Life) alive(x, y int, old bool) bool {
	return l.plane(old)[y][x/32]>>(x%32)&1 != 0
}

// plane is the current generation's, or the previous one's.
func (l *Life) plane(old bool) *plane {
	if old {
		return &l.p[(l.cur+2)%3]
	}
	return &l.p[l.cur]
}

// neighbours counts the live cells around (x, y) in p; outside the field is dead.
func neighbours(p *plane, x, y int) int {
	n := 0
	for yy := max(y-1, 0); yy <= min(y+1, LifeRows-1); yy++ {
		for xx := max(x-1, 0); xx <= min(x+1, LifeCols-1); xx++ {
			n += int(p[yy][xx/32] >> (xx % 32) & 1)
		}
	}
	return n - int(p[y][x/32]>>(x%32)&1)
}

// Step runs one generation. The new generation goes in the oldest plane; it
// is compared with the generation before the last one and with the last one
// (words, not cells).
func (l *Life) Step() {
	cur := &l.p[l.cur]
	next := (l.cur + 1) % 3
	nxt := &l.p[next]
	for y := range LifeRows {
		var row [lifeWord]uint32
		for x := range LifeCols {
			n := neighbours(cur, x, y)
			if n == 3 || n == 2 && cur[y][x/32]>>(x%32)&1 != 0 {
				row[x/32] |= 1 << (x % 32)
			}
		}
		nxt[y] = row
	}
	l.still = *nxt == *cur || *nxt == l.p[(l.cur+2)%3]
	l.cur = next
	l.gen++
}

// drawLife draws scene 5: the furniture with the seed's name in the title
// band, and the live cells of the generation the band shows.
func (r *Renderer) drawLife() {
	r.drawFurniture(seeds[r.life.seed].title, SceneLife, footerWord)
	p := r.life.plane(r.old)
	first := max((r.y0-lifeY0)/lifeCell, 0)
	last := min((r.y0+bandRows-1-lifeY0)/lifeCell, LifeRows-1)
	for y := first; y <= last; y++ {
		for w, bitsW := range p[y] {
			for ; bitsW != 0; bitsW &= bitsW - 1 {
				x := w*32 + bits.TrailingZeros32(bitsW)
				_ = r.band.FillRectangle(int16(lifeX0+x*lifeCell), int16(lifeY0+y*lifeCell), lifeCell, lifeCell, black)
			}
		}
	}
}
