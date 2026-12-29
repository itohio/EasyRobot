package main

// ToyQ is the push-toy skill: a tabular Q over nine situations (which side of the toy the target lies on, in each axis) and four push directions. One
// decision is a macro: walk to the cell behind the toy, then push in the chosen direction until the toy stops, is level with the target, has gone far enough or reaches the target.
// Its reward is the toy's progress towards the target (and 1 for reaching it), so the policy starts knowing nothing and improves only while the
// push-toy option runs: an agent that never runs it never learns the skill.
type ToyQ struct {
	q                 [9 * 4]float64
	alpha, gamma, eps float64
	maxPush, maxSteps int
	n                 int // the grid is n x n

	active  bool
	phase   int // 0 walk behind the toy, 1 push
	dir     Action
	s       int
	steps   int
	pushes  int
	start   int // toy-target distance when the macro began
	lastToy Point
}

// NewToyQ returns an untrained policy with the toyPolicy block of the config, for an n x n grid.
func NewToyQ(c AgentCfg, n int) *ToyQ {
	return &ToyQ{alpha: c.Value("alpha"), gamma: c.Value("gamma"), eps: c.Value("epsilon"), maxPush: int(c.Value("maxPushes")), maxSteps: int(c.Value("maxMacroSteps")), n: n}
}

func sign3(v int) int {
	switch {
	case v < 0:
		return 0
	case v == 0:
		return 1
	}
	return 2
}

func situation(toy, target Point) int { return sign3(target.X-toy.X)*3 + sign3(target.Y-toy.Y) }

func manhattan(a, b Point) int { return abs(a.X-b.X) + abs(a.Y-b.Y) }

func (t *ToyQ) best(s int) int {
	b, bv := 0, t.q[s*4]
	for a := 1; a < 4; a++ {
		if v := t.q[s*4+a]; v > bv {
			b, bv = a, v
		}
	}
	return b
}

func (t *ToyQ) maxQ(s int) float64 { return t.q[s*4+t.best(s)] }

// Start abandons a macro in progress without learning from it; the option calls it when it begins again after a pause.
func (t *ToyQ) Start() { t.active = false }

// finish scores the macro that just ended.
func (t *ToyQ) finish(learn bool, toy, target Point, solved, aborted bool) {
	t.active = false
	if !learn {
		return
	}
	var r, next float64
	switch {
	case aborted:
		r = -0.05
	case solved:
		r = 1
	default:
		r = 0.1*float64(t.start-manhattan(toy, target)) - 0.01
		next = t.gamma * t.maxQ(situation(toy, target))
	}
	i := t.s*4 + int(t.dir) - 1
	t.q[i] += t.alpha * (r + next - t.q[i])
}

// Act returns the next move of the skill. solved says the last step brought the toy to the target. free reports the cells the agent can walk
// through (the toy's cell is excluded here). learn false takes greedy decisions and updates nothing.
func (t *ToyQ) Act(rng *Rng, agent, toy, target Point, solved bool, free func(Point) bool, learn bool) Action {
	if t.active {
		ended := solved || t.steps >= t.maxSteps
		if t.phase == 1 {
			if toy == t.lastToy {
				ended = true // the push did not move it
			} else {
				t.pushes++
				aligned := (moveDX[t.dir] != 0 && toy.X == target.X) || (moveDY[t.dir] != 0 && toy.Y == target.Y)
				ended = ended || aligned || t.pushes >= t.maxPush
			}
		}
		if ended {
			t.finish(learn, toy, target, solved, false)
		}
	}
	if !t.active {
		t.s = situation(toy, target)
		a := t.best(t.s)
		if learn && rng.Float() < t.eps {
			a = rng.Intn(4)
		}
		t.dir, t.active, t.phase, t.steps, t.pushes, t.start = Action(a+1), true, 0, 0, 0, manhattan(toy, target)
	}
	t.steps++
	behind := Point{toy.X - moveDX[t.dir], toy.Y - moveDY[t.dir]}
	if t.phase == 0 && agent == behind {
		t.phase = 1
	}
	if t.phase == 1 {
		t.lastToy = toy
		return t.dir
	}
	a, ok := t.walk(agent, behind, func(p Point) bool { return p != toy && free(p) })
	if !ok {
		t.finish(learn, toy, target, false, true)
		return Stay
	}
	return a
}

// walk returns the first move of a shortest walk from from to to over free cells of the grid.
func (t *ToyQ) walk(from, to Point, free func(Point) bool) (Action, bool) {
	if !free(to) {
		return Stay, false
	}
	prev := make([]int8, t.n*t.n) // the move that reached each cell, 0 for not reached
	inGrid := func(p Point) bool { return p.X >= 0 && p.Y >= 0 && p.X < t.n && p.Y < t.n }
	q := []Point{to}
	prev[to.Y*t.n+to.X] = -1
	for len(q) > 0 {
		p := q[0]
		q = q[1:]
		for a := North; a <= East; a++ {
			nb := p.Add(a)
			if nb == from {
				// nb reaches p by the opposite move
				return [...]Action{Stay, South, North, East, West}[a], true
			}
			if inGrid(nb) && prev[nb.Y*t.n+nb.X] == 0 && free(nb) {
				prev[nb.Y*t.n+nb.X] = int8(a)
				q = append(q, nb)
			}
		}
	}
	return Stay, false
}

// probeSide is the arena width of the skill probe.
const probeSide = 12

var probeStarts [][3]Point // agent, toy, target of each fixed probe

func init() {
	r := NewRng(0xC0FFEE, 3)
	for len(probeStarts) < 10 {
		var s [3]Point
		for i := range s {
			s[i] = Point{2 + r.Intn(probeSide-4), 2 + r.Intn(probeSide-4)}
		}
		if s[0] != s[1] && s[0] != s[2] && s[1] != s[2] {
			probeStarts = append(probeStarts, s)
		}
	}
}

// Probe runs the frozen greedy policy from the 10 fixed starts in an open arena (an edge ring, the fall reflex on) for at most maxSteps each and
// returns the share that brought the toy to the target. It changes nothing and counts no life steps.
func (t *ToyQ) Probe(maxSteps int) float64 {
	solved := 0
	inside := func(p Point) bool { return p.X > 0 && p.Y > 0 && p.X < probeSide-1 && p.Y < probeSide-1 }
	for _, st := range probeStarts {
		c := &ToyQ{q: t.q, maxPush: t.maxPush, maxSteps: t.maxSteps, n: probeSide, gamma: t.gamma}
		agent, toy, target := st[0], st[1], st[2]
		for step := 0; step < maxSteps && toy != target; step++ {
			act := c.Act(nil, agent, toy, target, false, inside, false)
			nx := agent.Add(act)
			if !inside(nx) {
				continue
			}
			if nx == toy {
				pt := toy.Add(act)
				if !inside(pt) {
					continue
				}
				toy = pt
			}
			agent = nx
		}
		if toy == target {
			solved++
		}
	}
	return float64(solved) / float64(len(probeStarts))
}
