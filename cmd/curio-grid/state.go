package main

import "math"

// Class is a situation class: what the agent's view or a remembered neighbourhood holds, by priority.
type Class int

// Situation classes, in priority order (design 3.2 hazards first).
const (
	ClassEdgeNear Class = iota
	ClassScreen
	ClassEvilFace
	ClassFace
	ClassHand
	ClassCharger
	ClassToy
	ClassOpen
	numClasses
)

var classNames = [...]string{"edge-near", "screen-in-view", "evil-face", "face", "hand", "charger", "toy", "open"}

// Name is the class's name.
func (c Class) Name() string { return classNames[c] }

// numStates is the machine's state count: a class in one of four regions.
const numStates = int(numClasses) * 4

// region is the quadrant of p of the 24x24 grid split at 12; the agent has no other idea of the walls.
func region(p Point) int {
	r := 0
	if p.X >= 12 {
		r++
	}
	if p.Y >= 12 {
		r += 2
	}
	return r
}

// stateOf is the machine state of a class at p.
func stateOf(c Class, p Point) int { return int(c)*4 + region(p) }

// StateName names a machine state.
func StateName(s int) string { return classNames[s/4] + "@" + string(rune('0'+s%4)) }

// classify returns the class of a neighbourhood given by at(dx, dy) over radius r (the cell type and whether a face shows the mark), and edgeAt to say
// whether the cell is an edge or off the grid.
func classify(r int, at func(dx, dy int) (Cell, bool)) Class {
	var screen, evil, face, hand, charger, toy bool
	for dy := -r; dy <= r; dy++ {
		for dx := -r; dx <= r; dx++ {
			t, mark := at(dx, dy)
			switch {
			case t == Edge && abs(dx) <= 1 && abs(dy) <= 1:
				return ClassEdgeNear
			case t == TV:
				screen = true
			case t == Face && mark:
				evil = true
			case t == Face:
				face = true
			case t == Hand:
				hand = true
			case t == Charger:
				charger = true
			case t == Toy:
				toy = true
			}
		}
	}
	switch {
	case screen:
		return ClassScreen
	case evil:
		return ClassEvilFace
	case face:
		return ClassFace
	case hand:
		return ClassHand
	case charger:
		return ClassCharger
	case toy:
		return ClassToy
	}
	return ClassOpen
}

// ObsClass classifies an observation's view.
func ObsClass(o *Obs) Class {
	return classify(ViewSize/2, func(dx, dy int) (Cell, bool) { c := o.At(dx, dy); return c.Type, c.Mark })
}

// cellState is the machine state of standing at p, judged from memory: unseen cells read as open floor, faces known evil read as marked.
func cellState(m *Memory, p Point) int {
	c := classify(ViewSize/2, func(dx, dy int) (Cell, bool) {
		q := Point{p.X + dx, p.Y + dy}
		if !m.in(q) {
			return Edge, false
		}
		k := m.Known[m.idx(q)]
		if k == Unknown {
			return Floor, false
		}
		return k, k == Face && m.Evil[m.idx(q)]
	})
	return stateOf(c, p)
}

// stateStat is what is kept per machine state: the decayed visit count and the last 20 outcome errors.
type stateStat struct {
	n      float64
	last   int
	visits int
	win    [20]float64
	cnt    int
}

// Interest is the novelty bookkeeping of design 3.3: count novelty with recovery and learning progress of the outcome error, per machine state.
type Interest struct {
	st     [numStates]stateStat
	tau    float64
	lambda float64
	pe     bool // T-PE: the raw mean error replaces the learning progress
	minVis int
	succ   map[[2]int]map[int]int
	prevS  int
	prevK  int
	havePS bool
	lastTV map[Point]uint8
}

// NewInterest returns the bookkeeping with recovery time tau steps and weight lambda on the second term.
func NewInterest(tau, lambda float64, pe bool, minVisits int) *Interest {
	return &Interest{tau: tau, lambda: lambda, pe: pe, minVis: minVisits, succ: map[[2]int]map[int]int{}, lastTV: map[Point]uint8{}}
}

func (in *Interest) decayed(s, step int) float64 {
	st := &in.st[s]
	return st.n * math.Exp(-float64(step-st.last)/in.tau)
}

// Visit counts a step spent in state s.
func (in *Interest) Visit(s, step int) {
	st := &in.st[s]
	st.n = in.decayed(s, step) + 1
	st.last = step
	st.visits++
}

// Seen reports whether state s was ever visited.
func (in *Interest) Seen(s int) bool { return in.st[s].visits > 0 }

// predicted returns the successor state most often seen after (s, k), or -1.
func (in *Interest) predicted(s, k int) int {
	best, bn := -1, 0
	for next, n := range in.succ[[2]int{s, k}] {
		if n > bn || (n == bn && next < best) {
			best, bn = next, n
		}
	}
	return best
}

// Outcome closes the previous transition: the machine was in prevS running option kind prevK and is now in s. screenMoved says a screen pixel in view
// changed since the last step. It records the outcome error of the previous state and learns the successor.
func (in *Interest) Outcome(s int, screenMoved bool) float64 {
	if !in.havePS {
		return 0
	}
	e := 0.0
	if screenMoved || in.predicted(in.prevS, in.prevK) != s {
		e = 1
	}
	key := [2]int{in.prevS, in.prevK}
	if in.succ[key] == nil {
		in.succ[key] = map[int]int{}
	}
	in.succ[key][s]++
	st := &in.st[in.prevS]
	st.win[st.cnt%len(st.win)] = e
	st.cnt++
	return e
}

// Begin remembers the state and option kind of the step that is starting.
func (in *Interest) Begin(s, k int) { in.prevS, in.prevK, in.havePS = s, k, true }

// ScreenMoved compares the screen pixels in the view with those of the last step and keeps the new ones.
func (in *Interest) ScreenMoved(o *Obs) bool {
	moved := false
	now := map[Point]uint8{}
	for dy := -ViewSize / 2; dy <= ViewSize/2; dy++ {
		for dx := -ViewSize / 2; dx <= ViewSize/2; dx++ {
			if c := o.At(dx, dy); c.Type == TV {
				p := Point{o.Pos.X + dx, o.Pos.Y + dy}
				now[p] = c.Pix
				if old, ok := in.lastTV[p]; ok && old != c.Pix {
					moved = true
				}
			}
		}
	}
	in.lastTV = now
	return moved
}

// window returns the errors of the state's last visits in order, oldest first.
func (in *Interest) window(s int) []float64 {
	st := &in.st[s]
	n := min(st.cnt, len(st.win))
	out := make([]float64, 0, n)
	for i := st.cnt - n; i < st.cnt; i++ {
		out = append(out, st.win[i%len(st.win)])
	}
	return out
}

// Progress is the learning progress of state s: |mean of the older half - mean of the newer half| of its window, 0 until minVis outcomes exist. For
// T-PE it is the mean error of the window instead.
func (in *Interest) Progress(s int) float64 {
	w := in.window(s)
	if in.pe {
		if len(w) == 0 {
			return 0
		}
		return mean(w)
	}
	if len(w) < in.minVis {
		return 0
	}
	h := len(w) / 2
	return math.Abs(mean(w[len(w)-h:]) - mean(w[:h]))
}

func mean(v []float64) float64 {
	t := 0.0
	for _, x := range v {
		t += x
	}
	return t / float64(len(v))
}

// Novelty is n_s = 1/sqrt(1 + N_s) with N_s decayed to step.
func (in *Interest) Novelty(s, step int) float64 { return 1 / math.Sqrt(1+in.decayed(s, step)) }

// Value is the interest of state s: n_s + lambda * progress.
func (in *Interest) Value(s, step int) float64 { return in.Novelty(s, step) + in.lambda*in.Progress(s) }

// NoLongerNovel reports n_s < nu and progress < eps (for T-PE the error plays the progress).
func (in *Interest) NoLongerNovel(s, step int, nu, eps float64) bool {
	return in.Novelty(s, step) < nu && in.Progress(s) < eps
}

// Best returns the seen state of highest interest and its value, or -1.
func (in *Interest) Best(step int) (int, float64) {
	best, bv := -1, math.Inf(-1)
	for s := 0; s < numStates; s++ {
		if !in.Seen(s) {
			continue
		}
		if v := in.Value(s, step); v > bv {
			best, bv = s, v
		}
	}
	return best, bv
}
