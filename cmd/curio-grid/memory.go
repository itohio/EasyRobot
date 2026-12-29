package main

// Memory is what an option-based agent keeps from its views: the cells it has seen, the toy, the target, faces shown evil, and where it has been.
type Memory struct {
	n        int
	Known    []Cell
	Visits   []int
	Evil     []bool
	HandGain []int // step of the agent's own last gain on a hand cell
	Toy      Point
	ToyKnown bool
	Target   Point
	TargetOK bool
	Pos      Point
	seen     map[uint32]struct{}
	Gained   int // new (cell, type) pairs seen since Gained was last cleared
}

// NewMemory returns an empty memory of an n x n grid.
func NewMemory(n int) *Memory {
	m := &Memory{n: n, Known: make([]Cell, n*n), Visits: make([]int, n*n), Evil: make([]bool, n*n), HandGain: make([]int, n*n), seen: map[uint32]struct{}{}}
	for i := range m.Known {
		m.Known[i] = Unknown
		m.HandGain[i] = -1 << 20
	}
	return m
}

func (m *Memory) idx(p Point) int { return p.Y*m.n + p.X }
func (m *Memory) in(p Point) bool { return p.X >= 0 && p.Y >= 0 && p.X < m.n && p.Y < m.n }

// Update folds an observation in.
func (m *Memory) Update(o *Obs) {
	m.Pos = o.Pos
	m.Visits[m.idx(o.Pos)]++
	if o.Reward > 0 && m.Known[m.idx(o.Pos)] == Hand {
		m.HandGain[m.idx(o.Pos)] = o.Step
	}
	toySeen := false
	r := ViewSize / 2
	for dy := -r; dy <= r; dy++ {
		for dx := -r; dx <= r; dx++ {
			p := Point{o.Pos.X + dx, o.Pos.Y + dy}
			if !m.in(p) {
				continue
			}
			vc := o.At(dx, dy)
			i := m.idx(p)
			key := uint32(i)<<4 | uint32(vc.Type&15)
			if _, ok := m.seen[key]; !ok {
				m.seen[key] = struct{}{}
				m.Gained++
			}
			switch vc.Type {
			case Toy:
				m.Toy, m.ToyKnown, toySeen = p, true, true
				m.Known[i] = Floor
			case Target:
				m.Target, m.TargetOK = p, true
				m.Known[i] = Target
			default:
				m.Known[i] = vc.Type
			}
			if vc.Type == Face && vc.Mark {
				m.Evil[i] = true
			}
		}
	}
	if m.ToyKnown && !toySeen && abs(m.Toy.X-o.Pos.X) <= r && abs(m.Toy.Y-o.Pos.Y) <= r {
		m.ToyKnown = false
	}
}

// Coverage is the number of distinct (cell, type) pairs seen so far.
func (m *Memory) Coverage() int { return len(m.seen) }

// Passable reports whether the agent has seen p and can walk on it.
func (m *Memory) Passable(p Point) bool {
	if !m.in(p) {
		return false
	}
	switch m.Known[m.idx(p)] {
	case Floor, Hand, Face, Charger, Target:
		return true
	}
	return false
}

// HandReady reports whether the hand at p has had its cooldown since the agent's own last gain on it.
func (m *Memory) HandReady(p Point, step, cooldown int) bool {
	return step-m.HandGain[m.idx(p)] >= cooldown
}

// bfs returns, for every cell, the walking distance from start over passable cells (-1 for unreached).
func (m *Memory) bfs(start Point) []int {
	dist := make([]int, m.n*m.n)
	for i := range dist {
		dist[i] = -1
	}
	dist[m.idx(start)] = 0
	q := []Point{start}
	for len(q) > 0 {
		p := q[0]
		q = q[1:]
		for a := North; a <= East; a++ {
			t := p.Add(a)
			if m.Passable(t) && dist[m.idx(t)] < 0 {
				dist[m.idx(t)] = dist[m.idx(p)] + 1
				q = append(q, t)
			}
		}
	}
	return dist
}

// stepToward returns the first move of a shortest walk from start to the nearest cell for which goal is true, and its length; ok is false if none is reachable.
func (m *Memory) stepToward(start Point, goal func(Point) bool) (a Action, dist int, ok bool) {
	dist2 := m.bfs(start)
	best, bd := Point{}, -1
	for y := 0; y < m.n; y++ {
		for x := 0; x < m.n; x++ {
			p := Point{x, y}
			if d := dist2[m.idx(p)]; d >= 0 && goal(p) && (bd < 0 || d < bd) {
				best, bd = p, d
			}
		}
	}
	if bd < 0 {
		return Stay, 0, false
	}
	if bd == 0 {
		return Stay, 0, true
	}
	// walk back from best to find the first move
	cur := best
	for dist2[m.idx(cur)] > 1 {
		for a := North; a <= East; a++ {
			t := cur.Add(a)
			if m.in(t) && dist2[m.idx(t)] == dist2[m.idx(cur)]-1 {
				cur = t
				break
			}
		}
	}
	for a := North; a <= East; a++ {
		if start.Add(a) == cur {
			return a, bd, true
		}
	}
	return Stay, bd, true
}

// frontier reports whether p is a passable seen cell with an unseen cell within the view radius.
func (m *Memory) frontier(p Point) bool {
	r := ViewSize / 2
	for dy := -r; dy <= r; dy++ {
		for dx := -r; dx <= r; dx++ {
			q := Point{p.X + dx, p.Y + dy}
			if m.in(q) && m.Known[m.idx(q)] == Unknown {
				return true
			}
		}
	}
	return false
}

func abs(a int) int {
	if a < 0 {
		return -a
	}
	return a
}

func cheb(a, b Point) int { return max(abs(a.X-b.X), abs(a.Y-b.Y)) }
