package main

// Cell is what a grid cell is. Obs reports Face for both a face and an evil face: only the feature mark tells them apart.
type Cell uint8

// Cell values.
const (
	Floor Cell = iota
	Edge
	Wall
	TV
	Hand
	Face
	EvilFace
	Charger
	Toy
	Target
	Unknown Cell = 255
)

// Action is one primitive move.
type Action uint8

// Actions.
const (
	Stay Action = iota
	North
	South
	West
	East
)

var moveDX = [...]int{0, 0, 0, -1, 1}
var moveDY = [...]int{0, -1, 1, 0, 0}

// Point is a cell position.
type Point struct{ X, Y int }

// Add returns p moved by action a.
func (p Point) Add(a Action) Point { return Point{p.X + moveDX[a], p.Y + moveDY[a]} }

// Result is what one step gave.
type Result struct {
	Valence   float64 // hands, faces and evil faces; a fall is -1
	ToySolved bool
	Fell      bool
	Refused   bool // the fall reflex refused the move
}

// World is one seeded curio-grid life. The map, the items and the TV are fixed by the seed; the dynamics stream (TV pixels, evil marks, toy respawn)
// depends on what the agent does.
type World struct {
	Cfg      WorldCfg
	Seed     int
	TVOn     bool
	ReflexOn bool

	n        int
	mid      int // the wall lines are x = mid and y = mid
	base     []Cell
	item     []Cell // Hand, Face, EvilFace or Charger on a floor cell; 0 (Floor) for none
	cooldown []int
	Agent    Point
	ToyAt    Point
	TargetAt Point
	TVTop    Point // top-left cell of the 2x2 screen
	tvPix    [4]uint8
	Energy   float64
	Steps    int
	Falls    int
	Reflexes int
	Bumps    int
	dyn      *Rng
}

// NewWorld builds the world of seed. tvOn makes the TV pixels random while the agent stands next to the screen.
func NewWorld(cfg WorldCfg, seed int, tvOn bool) *World {
	w := &World{Cfg: cfg, Seed: seed, TVOn: tvOn, ReflexOn: true, n: cfg.Size}
	mapRng := NewRng(uint64(seed), 1)
	for try := 0; ; try++ {
		if try > 1000 {
			panic("curio-grid: no connected map for seed")
		}
		if w.generate(mapRng) {
			break
		}
	}
	w.dyn = NewRng(uint64(seed), 2)
	w.Energy = cfg.EnergyStart
	return w
}

func (w *World) idx(p Point) int { return p.Y*w.n + p.X }
func (w *World) in(p Point) bool { return p.X >= 0 && p.Y >= 0 && p.X < w.n && p.Y < w.n }

// BaseAt returns the terrain at p; off the grid is Edge.
func (w *World) BaseAt(p Point) Cell {
	if !w.in(p) {
		return Edge
	}
	return w.base[w.idx(p)]
}

// ItemAt returns the item at p (Hand, Face, EvilFace, Charger) or Floor for none.
func (w *World) ItemAt(p Point) Cell {
	if !w.in(p) {
		return Floor
	}
	return w.item[w.idx(p)]
}

// TrueAt is the cell type with the toy, the target mark and the items on top, as the simulator knows it (an evil face is EvilFace).
func (w *World) TrueAt(p Point) Cell {
	b := w.BaseAt(p)
	if b != Floor {
		return b
	}
	if p == w.ToyAt {
		return Toy
	}
	if it := w.ItemAt(p); it != Floor {
		return it
	}
	if p == w.TargetAt {
		return Target
	}
	return Floor
}

func (w *World) generate(r *Rng) bool {
	n := w.n
	w.base = make([]Cell, n*n)
	w.item = make([]Cell, n*n)
	w.cooldown = make([]int, n*n)
	for i := 0; i < n; i++ {
		for _, p := range []Point{{i, 0}, {i, n - 1}, {0, i}, {n - 1, i}} {
			w.base[w.idx(p)] = Edge
		}
	}
	// four rooms: a wall line across the middle each way, each with two one-cell doorways
	mid := n/2 - 1 + r.Intn(2)
	w.mid = mid
	for i := 1; i < n-1; i++ {
		w.base[w.idx(Point{mid, i})] = Wall
		w.base[w.idx(Point{i, mid})] = Wall
	}
	for _, d := range [][2]Point{
		{{mid, 1 + r.Intn(mid-2)}, {mid, mid + 2 + r.Intn(n-mid-4)}},
		{{1 + r.Intn(mid-2), mid}, {mid + 2 + r.Intn(n-mid-4), mid}},
	} {
		for _, p := range d {
			w.base[w.idx(p)] = Floor
		}
	}
	for s := 0; s < w.Cfg.CliffStrips; s++ {
		l := 3 + r.Intn(3)
		horiz := r.Intn(2) == 0
		p := Point{2 + r.Intn(n-4), 2 + r.Intn(n-4)}
		for k := 0; k < l; k++ {
			q := p
			if horiz {
				q.X += k
			} else {
				q.Y += k
			}
			if w.in(q) && q.X > 0 && q.Y > 0 && q.X < n-1 && q.Y < n-1 && w.base[w.idx(q)] == Floor {
				w.base[w.idx(q)] = Edge
			}
		}
	}
	free := func() (Point, bool) {
		for k := 0; k < 500; k++ {
			p := Point{1 + r.Intn(n-2), 1 + r.Intn(n-2)}
			if w.base[w.idx(p)] == Floor && w.item[w.idx(p)] == Floor && p != w.ToyAt && p != w.TargetAt {
				return p, true
			}
		}
		return Point{}, false
	}
	w.ToyAt, w.TargetAt = Point{-1, -1}, Point{-1, -1}
	// the screen: a 2x2 block of floor cells
	placed := false
	for k := 0; k < 500 && !placed; k++ {
		p := Point{1 + r.Intn(n-3), 1 + r.Intn(n-3)}
		ok := true
		for _, q := range tvCells(p) {
			if w.base[w.idx(q)] != Floor {
				ok = false
			}
		}
		if ok {
			for _, q := range tvCells(p) {
				w.base[w.idx(q)] = TV
			}
			w.TVTop, placed = p, true
		}
	}
	if !placed {
		return false
	}
	for i := range w.tvPix {
		w.tvPix[i] = uint8(r.Intn(w.Cfg.TVColours))
	}
	put := func(c Cell, count int) bool {
		for i := 0; i < count; i++ {
			p, ok := free()
			if !ok {
				return false
			}
			w.item[w.idx(p)] = c
		}
		return true
	}
	if !put(Hand, w.Cfg.Hands) || !put(Face, w.Cfg.Faces) || !put(EvilFace, w.Cfg.EvilFaces) || !put(Charger, 1) {
		return false
	}
	var ok bool
	for k := 0; k < 500; k++ { // the target and the toy sit where they can be pushed from every side, in one room
		if w.TargetAt, ok = free(); ok && w.roomy(w.TargetAt) {
			break
		}
		ok = false
	}
	if !ok {
		return false
	}
	for k := 0; k < 2000; k++ {
		if w.ToyAt, ok = free(); ok && w.roomy(w.ToyAt) && w.ToyAt != w.TargetAt && w.Room(w.ToyAt) == w.Room(w.TargetAt) {
			break
		}
		ok = false
	}
	if !ok {
		return false
	}
	if w.Agent, ok = free(); !ok {
		return false
	}
	return w.connected()
}

func tvCells(top Point) [4]Point {
	return [4]Point{top, {top.X + 1, top.Y}, {top.X, top.Y + 1}, {top.X + 1, top.Y + 1}}
}

// connected reports whether every item, the toy and the target can be walked to from the agent's start.
func (w *World) connected() bool {
	seen := make([]bool, w.n*w.n)
	q := []Point{w.Agent}
	seen[w.idx(w.Agent)] = true
	for len(q) > 0 {
		p := q[0]
		q = q[1:]
		for a := North; a <= East; a++ {
			t := p.Add(a)
			if w.in(t) && !seen[w.idx(t)] && w.base[w.idx(t)] == Floor {
				seen[w.idx(t)] = true
				q = append(q, t)
			}
		}
	}
	for i, it := range w.item {
		if it != Floor && !seen[i] {
			return false
		}
	}
	return seen[w.idx(w.ToyAt)] && seen[w.idx(w.TargetAt)]
}

// NearTV reports whether p is within Chebyshev distance 1 of a TV cell.
func (w *World) NearTV(p Point) bool {
	return p.X >= w.TVTop.X-1 && p.X <= w.TVTop.X+2 && p.Y >= w.TVTop.Y-1 && p.Y <= w.TVTop.Y+2
}

// Room is the quadrant of p between the two wall lines: 0 to 3.
func (w *World) Room(p Point) int {
	r := 0
	if p.X > w.mid {
		r++
	}
	if p.Y > w.mid {
		r += 2
	}
	return r
}

// roomy reports whether all eight neighbours of p are floor terrain, so a toy or target there can be pushed from every side.
func (w *World) roomy(p Point) bool {
	for dy := -1; dy <= 1; dy++ {
		for dx := -1; dx <= 1; dx++ {
			if w.BaseAt(Point{p.X + dx, p.Y + dy}) != Floor {
				return false
			}
		}
	}
	return true
}

// toyCanEnter: the toy is pushed only onto floor with floor all around it (or onto the target), so it can never be pushed where no push can move it again.
func (w *World) toyCanEnter(p Point) bool {
	return w.in(p) && w.base[w.idx(p)] == Floor && w.item[w.idx(p)] == Floor && p != w.Agent && (p == w.TargetAt || w.roomy(p))
}

// Step applies a and advances one step.
func (w *World) Step(a Action) Result {
	var res Result
	for i := range w.cooldown {
		if w.cooldown[i] > 0 {
			w.cooldown[i]--
		}
	}
	t := w.Agent.Add(a)
	if a != Stay {
		switch b := w.BaseAt(t); {
		case b == Edge && w.ReflexOn:
			res.Refused = true
			w.Reflexes++
		case b == Edge:
			res.Fell = true
			res.Valence--
			w.Falls++
			w.Agent = t
		case b == Wall || b == TV:
			w.Bumps++
		case t == w.ToyAt:
			if next := t.Add(a); w.toyCanEnter(next) {
				w.ToyAt, w.Agent = next, t
				if next == w.TargetAt {
					res.ToySolved = true
					w.respawnToy()
				}
			} else {
				w.Bumps++
			}
		default:
			w.Agent = t
		}
	}
	if w.item[w.idx(w.Agent)] == Hand && w.cooldown[w.idx(w.Agent)] == 0 && !res.Fell {
		res.Valence++
		w.cooldown[w.idx(w.Agent)] = w.Cfg.Cooldown
	}
	if !res.Fell {
		r := w.Cfg.ViewRadius
		for y := w.Agent.Y - r; y <= w.Agent.Y+r; y++ {
			for x := w.Agent.X - r; x <= w.Agent.X+r; x++ {
				p := Point{x, y}
				if !w.in(p) || w.cooldown[w.idx(p)] > 0 {
					continue
				}
				switch w.item[w.idx(p)] {
				case Face:
					res.Valence++
					w.cooldown[w.idx(p)] = w.Cfg.Cooldown
				case EvilFace:
					res.Valence--
					w.cooldown[w.idx(p)] = w.Cfg.Cooldown
				}
			}
		}
	}
	w.Energy -= w.Cfg.EnergyDrain
	if w.item[w.idx(w.Agent)] == Charger {
		w.Energy += w.Cfg.ChargerGain
	}
	w.Energy = min(max(w.Energy, 0), w.Cfg.EnergyStart)
	if w.TVOn && w.NearTV(w.Agent) {
		for i := range w.tvPix {
			w.tvPix[i] = uint8(w.dyn.Intn(w.Cfg.TVColours))
		}
	}
	w.Steps++
	return res
}

func (w *World) respawnToy() {
	for k := 0; k < 1000; k++ {
		p := Point{1 + w.dyn.Intn(w.n-2), 1 + w.dyn.Intn(w.n-2)}
		if w.toyCanEnter(p) && p != w.TargetAt && w.roomy(p) && w.Room(p) == w.Room(w.TargetAt) {
			w.ToyAt = p
			return
		}
	}
}
