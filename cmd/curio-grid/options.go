package main

// Body is what an agent works with each step: its memory, the current observation, its own random stream and the push-toy policy.
type Body struct {
	Mem *Memory
	Obs *Obs
	Rng *Rng
	Toy *ToyQ
	Cfg *Config
}

// OptKind names an option of the shared library (design 4.1).
type OptKind int

// Option kinds.
const (
	OptGoTo OptKind = iota
	OptExplore
	OptWander
	OptPushToy
	OptOrbit
	OptBackOff
	OptCharge
	OptObserve
	OptGoToState
)

var optNames = [...]string{"go-to", "explore-frontier", "wander", "push-toy", "orbit", "back-off", "charge", "observe", "go-to-state"}

// Option runs until it ends or its step cap. Target is the cell type of go-to, Away the thing back-off moves away from (Edge or EvilFace).
type Option struct {
	Kind   OptKind
	Target Cell
	Away   Cell
	State  int  // go-to-state: the machine state to walk to
	Hold   bool // observe: stay until the cap instead of for one step
	Max    int
	n      int
	ended  bool
	begun  bool
}

// Name is the option's name for ledgers.
func (o *Option) Name() string {
	if o.Kind == OptGoTo {
		return "go-to-" + cellName(o.Target)
	}
	if o.Kind == OptBackOff {
		return "back-off-" + cellName(o.Away)
	}
	return optNames[o.Kind]
}

func cellName(c Cell) string {
	return [...]string{"floor", "edge", "wall", "tv", "hand", "face", "evil-face", "charger", "toy", "target"}[c]
}

// Ended reports whether the option is over and the agent must choose again.
func (o *Option) Ended() bool { return o.ended }

// Act returns the option's next move; the option marks itself ended when it has finished or reached its cap.
func (o *Option) Act(b *Body) Action {
	if !o.begun {
		o.begun = true
		b.Toy.Start()
	}
	a, done := o.act(b)
	o.n++
	if done || (o.Max > 0 && o.n >= o.Max) {
		o.ended = true
	}
	return a
}

func (o *Option) act(b *Body) (Action, bool) {
	m, pos := b.Mem, b.Obs.Pos
	switch o.Kind {
	case OptObserve:
		return Stay, !o.Hold
	case OptExplore:
		if a, _, ok := m.stepToward(pos, m.frontier); ok {
			return a, false
		}
		return randomMove(b), true
	case OptWander:
		return wander(b), false
	case OptGoTo:
		return goTo(b, o.Target)
	case OptCharge:
		if m.Known[m.idx(pos)] == Charger {
			return Stay, b.Obs.Energy >= 95
		}
		if a, _, ok := m.stepToward(pos, func(p Point) bool { return m.Known[m.idx(p)] == Charger }); ok {
			return a, false
		}
		return exploreStep(b)
	case OptPushToy:
		if !m.ToyKnown || !m.TargetOK {
			return exploreStep(b)
		}
		for a := North; a <= East; a++ { // the cell behind the toy must be seen before the skill can walk to it
			if t := m.Toy.Add(a); m.in(t) && m.Known[m.idx(t)] == Unknown {
				if step, _, ok := m.stepToward(pos, func(p Point) bool { return p != m.Toy && cheb(p, m.Toy) <= 1 }); ok {
					b.Toy.Start()
					return step, false
				}
				break
			}
		}
		free := func(p Point) bool { return m.Passable(p) && p != m.Toy }
		return b.Toy.Act(b.Rng, pos, m.Toy, m.Target, b.Obs.ToySolved, free, true), false
	case OptOrbit:
		return orbit(b), false
	case OptGoToState:
		if a, _, ok := m.stepToward(pos, func(p Point) bool { return p != pos && m.Passable(p) && cellState(m, p) == o.State }); ok {
			return a, false
		}
		return exploreStep(b)
	case OptBackOff:
		return backOff(b, o.Away)
	}
	return Stay, true
}

func exploreStep(b *Body) (Action, bool) {
	if a, _, ok := b.Mem.stepToward(b.Obs.Pos, b.Mem.frontier); ok {
		return a, false
	}
	return randomMove(b), false
}

func randomMove(b *Body) Action {
	var opts []Action
	for a := North; a <= East; a++ {
		if b.Mem.Passable(b.Obs.Pos.Add(a)) {
			opts = append(opts, a)
		}
	}
	if len(opts) == 0 {
		return Stay
	}
	return opts[b.Rng.Intn(len(opts))]
}

// wander walks to the least-visited seen cell, nearest first.
func wander(b *Body) Action {
	m := b.Mem
	dist := m.bfs(b.Obs.Pos)
	best, bv, bd := Point{-1, -1}, 1<<30, 1<<30
	for y := 0; y < m.n; y++ {
		for x := 0; x < m.n; x++ {
			p := Point{x, y}
			d := dist[m.idx(p)]
			if d <= 0 {
				continue
			}
			if v := m.Visits[m.idx(p)]; v < bv || (v == bv && d < bd) {
				best, bv, bd = p, v, d
			}
		}
	}
	if best.X < 0 {
		return randomMove(b)
	}
	a, _, _ := m.stepToward(b.Obs.Pos, func(p Point) bool { return p == best })
	return a
}

func goTo(b *Body, target Cell) (Action, bool) {
	m, pos := b.Mem, b.Obs.Pos
	goal := func(p Point) bool {
		if m.Known[m.idx(p)] != target {
			return false
		}
		switch target {
		case Hand:
			return m.HandReady(p, b.Obs.Step, b.Cfg.World.Cooldown)
		case Face:
			return !m.Evil[m.idx(p)]
		}
		return true
	}
	if target == Toy {
		if !m.ToyKnown {
			return exploreStep(b)
		}
		goal = func(p Point) bool { return p == m.Toy }
	}
	a, d, ok := m.stepToward(pos, goal)
	if !ok {
		return exploreStep(b)
	}
	if target == Face {
		return a, d <= 1
	}
	return a, d == 0
}

func backOff(b *Body, away Cell) (Action, bool) {
	m, pos := b.Mem, b.Obs.Pos
	var threats []Point
	for dy := -2; dy <= 2; dy++ {
		for dx := -2; dx <= 2; dx++ {
			p := Point{pos.X + dx, pos.Y + dy}
			if !m.in(p) {
				if away == Edge {
					threats = append(threats, p)
				}
				continue
			}
			k := m.Known[m.idx(p)]
			if (away == Edge && k == Edge) || (away == EvilFace && k == Face && m.Evil[m.idx(p)]) {
				threats = append(threats, p)
			}
		}
	}
	if len(threats) == 0 {
		return Stay, true
	}
	near := func(p Point) int {
		d := 1 << 30
		for _, t := range threats {
			d = min(d, abs(p.X-t.X)+abs(p.Y-t.Y))
		}
		return d
	}
	best, bv := Stay, near(pos)
	for a := North; a <= East; a++ {
		if t := pos.Add(a); m.Passable(t) && near(t) > bv {
			best, bv = a, near(t)
		}
	}
	return best, false
}

func orbit(b *Body) Action {
	m, pos := b.Mem, b.Obs.Pos
	best, bd := Point{-1, -1}, 1<<30
	for y := 0; y < m.n; y++ {
		for x := 0; x < m.n; x++ {
			p := Point{x, y}
			switch m.Known[m.idx(p)] {
			case Face, Hand, TV:
			default:
				continue
			}
			if d := abs(p.X-pos.X) + abs(p.Y-pos.Y); d < bd {
				best, bd = p, d
			}
		}
	}
	if best.X < 0 {
		return randomMove(b)
	}
	bestA, bs := Stay, -1<<30
	for a := North; a <= East; a++ {
		t := pos.Add(a)
		if !m.Passable(t) {
			continue
		}
		cross := (pos.X-best.X)*(t.Y-best.Y) - (pos.Y-best.Y)*(t.X-best.X)
		if s := -10*abs(cheb(t, best)-2) + cross; s > bs {
			bestA, bs = a, s
		}
	}
	return bestA
}

// canBackOff reports whether a move away from the nearest threat of that kind exists.
func canBackOff(b *Body, away Cell) bool {
	a, _ := backOff(b, away)
	return a != Stay
}
