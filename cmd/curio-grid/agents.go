package main

import (
	"fmt"
	"math"
	"strings"
)

// Label says what an agent was doing in a step, for the ledger.
type Label struct {
	State, Focus, Reason string
	Truth, Committed     Class
	Judged               bool // a judge agent: Truth and Committed are set
}

// Agent is a decision layer. Everything below it (the world, the fall reflex, the options) is shared.
type Agent interface {
	Name() string
	Act(b *Body) (Action, Label)
}

// AgentNames lists the baseline agents of this step in a fixed order.
var AgentNames = []string{"B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "T-PE", "T-multi", "T-single", "Spec-novelty", "Spec-skill", "Spec-valence", "Spec-energy"}

// NewAgent builds the named baseline with its configured parameters.
func NewAgent(name string, cfg *Config, rng *Rng) (Agent, error) {
	if strings.HasPrefix(name, "H4-") {
		return newH4(name, cfg, rng)
	}
	if ag, ok := newFocusAgent(name, cfg, rng); ok {
		return ag, nil
	}
	ac := cfg.Agents[name]
	switch name {
	case "B0":
		return &b0{max: int(ac.Value("maxOptionSteps"))}, nil
	case "B1":
		return newWalker("B1", cfg, ac.Value("epsilon"), ac.Value("optimisticInit"), 0), nil
	case "B6":
		return newWalker("B6", cfg, ac.Value("epsilon"), ac.Value("optimisticInit"), ac.Value("emaRate")), nil
	case "B2":
		return &b2{c: ac, max: int(ac.Value("maxOptionSteps"))}, nil
	case "B3":
		return &b3{c: ac, max: int(ac.Value("maxOptionSteps"))}, nil
	case "B5":
		return newB5(ac, cfg), nil
	}
	return nil, fmt.Errorf("unknown agent %q", name)
}

// runner holds the option being run; choose is called when none is running or it has ended.
type runner struct{ cur *Option }

func (r *runner) act(b *Body, choose func() *Option) (Action, string) {
	if r.cur == nil || r.cur.Ended() {
		r.cur = choose()
	}
	return r.cur.Act(b), r.cur.Name()
}

// ---- B0: random option choice ----

type b0 struct {
	runner
	max int
}

func (a *b0) Name() string { return "B0" }

func (a *b0) Act(b *Body) (Action, Label) {
	act, name := a.runner.act(b, func() *Option {
		list := []Option{
			{Kind: OptGoTo, Target: Hand}, {Kind: OptGoTo, Target: Face}, {Kind: OptGoTo, Target: Charger}, {Kind: OptExplore},
			{Kind: OptPushToy}, {Kind: OptOrbit}, {Kind: OptBackOff, Away: Edge}, {Kind: OptObserve},
		}
		o := list[b.Rng.Intn(len(list))]
		o.Max = a.max
		return &o
	})
	return act, Label{State: name, Focus: "random"}
}

// ---- B1 and B6: curiosity walkers with no map and no options ----

// walker steps to the neighbouring cell with the highest bonus estimate. The bonus of B1 is 1/sqrt(N) of the observation hash seen there; the bonus of
// B6 is the running mean of the forward model's error on arriving there. A cell never visited has the optimistic value.
type walker struct {
	name      string
	eps, init float64
	ema       float64 // 0 for count-based
	count     map[uint64]int
	model     map[[2]uint64]uint64
	bonus     map[Point]float64
	blocked   map[Point]bool
	havePrev  bool
	prevPos   Point
	prevAct   Action
	prevHash  uint64
}

func newWalker(name string, _ *Config, eps, init, ema float64) *walker {
	return &walker{name: name, eps: eps, init: init, ema: ema, count: map[uint64]int{}, model: map[[2]uint64]uint64{}, bonus: map[Point]float64{}, blocked: map[Point]bool{}}
}

func (w *walker) Name() string { return w.name }

func (w *walker) Act(b *Body) (Action, Label) {
	h := b.Obs.Hash()
	pos := b.Obs.Pos
	if w.havePrev && w.prevAct != Stay && pos == w.prevPos {
		w.blocked[w.prevPos.Add(w.prevAct)] = true
	}
	if w.ema == 0 {
		w.count[h]++
		w.bonus[pos] = 1 / math.Sqrt(float64(w.count[h]))
	} else if w.havePrev {
		e := 1.0
		if pred, ok := w.model[[2]uint64{w.prevHash, uint64(w.prevAct)}]; ok && pred == h {
			e = 0
		}
		w.model[[2]uint64{w.prevHash, uint64(w.prevAct)}] = h
		old, ok := w.bonus[pos]
		if !ok {
			old = w.init
		}
		w.bonus[pos] = (1-w.ema)*old + w.ema*e
	}
	act := Stay
	if b.Rng.Float() < w.eps {
		act = Action(1 + b.Rng.Intn(4))
	} else {
		best, ties := math.Inf(-1), 0
		for a := North; a <= East; a++ {
			t := pos.Add(a)
			v := w.init
			if w.blocked[t] || !b.Mem.in(t) {
				v = -1
			} else if x, ok := w.bonus[t]; ok {
				v = x
			}
			switch {
			case v > best:
				best, act, ties = v, a, 1
			case v == best:
				ties++
				if b.Rng.Intn(ties) == 0 {
					act = a
				}
			}
		}
	}
	w.havePrev, w.prevPos, w.prevAct, w.prevHash = true, pos, act, h
	return act, Label{State: "step", Focus: "novelty"}
}

// ---- drives, shared by B3 and B5 ----

// Drive is a named metric an agent can pursue.
type Drive int

// Drives of the design (3.3).
const (
	DNovelty Drive = iota
	DSkill
	DValence
	DEnergy
	numDrives
)

var driveNames = [...]string{"novelty", "skill:push-toy", "valence", "energy"}

// driver turns a drive into an option from what the agent knows; it keeps the one bit of state valence needs, when it last lingered by a face.
type driver struct{ lingerAt int }

func (d *driver) option(b *Body, drive Drive, max int) *Option {
	m := b.Mem
	switch drive {
	case DEnergy:
		return &Option{Kind: OptCharge, Max: max}
	case DSkill:
		return &Option{Kind: OptPushToy, Max: max}
	case DValence:
		for y := 0; y < m.n; y++ {
			for x := 0; x < m.n; x++ {
				p := Point{x, y}
				if m.Known[m.idx(p)] == Hand && m.HandReady(p, b.Obs.Step, b.Cfg.World.Cooldown) {
					return &Option{Kind: OptGoTo, Target: Hand, Max: max}
				}
			}
		}
		if d.faceNear(b) && b.Obs.Step >= d.lingerAt {
			d.lingerAt = b.Obs.Step + b.Cfg.World.Cooldown + 5
			return &Option{Kind: OptObserve, Hold: true, Max: b.Cfg.World.Cooldown + 1}
		}
		if d.knownGoodFace(m) {
			return &Option{Kind: OptGoTo, Target: Face, Max: max}
		}
		return &Option{Kind: OptExplore, Max: max}
	}
	if _, _, ok := m.stepToward(b.Obs.Pos, m.frontier); ok {
		return &Option{Kind: OptExplore, Max: max}
	}
	return &Option{Kind: OptWander, Max: max}
}

func (d *driver) knownGoodFace(m *Memory) bool {
	for i, k := range m.Known {
		if k == Face && !m.Evil[i] {
			return true
		}
	}
	return false
}

// faceNear reports a face not known evil within distance 1 of the agent.
func (d *driver) faceNear(b *Body) bool {
	m, pos := b.Mem, b.Obs.Pos
	for dy := -1; dy <= 1; dy++ {
		for dx := -1; dx <= 1; dx++ {
			p := Point{pos.X + dx, pos.Y + dy}
			if m.in(p) && m.Known[m.idx(p)] == Face && !m.Evil[m.idx(p)] {
				return true
			}
		}
	}
	return false
}

func energyDeficit(c WorldCfg, e float64) float64 { return max(0, c.EnergySet-e) / c.EnergySet }

// ---- B3: the fixed designer schedule ----

type b3 struct {
	runner
	driver
	c   AgentCfg
	max int
}

func (a *b3) Name() string { return "B3" }

func (a *b3) Act(b *Body) (Action, Label) {
	drive := a.schedule(b)
	act, name := a.runner.act(b, func() *Option { drive = a.schedule(b); return a.driver.option(b, drive, a.max) })
	return act, Label{State: name, Focus: driveNames[drive]}
}

// schedule: charge below chargeBelow; else skill in the first part of life, valence in the second, novelty in the last.
func (a *b3) schedule(b *Body) Drive {
	if b.Obs.Energy < a.c.Value("chargeBelow") {
		return DEnergy
	}
	f := float64(b.Obs.Step) / float64(b.Cfg.World.LifeSteps)
	switch {
	case f < a.c.Value("skillEnd"):
		return DSkill
	case f < a.c.Value("valenceEnd"):
		return DValence
	}
	return DNovelty
}

// ---- B5: LP bandit over drives ----

type b5 struct {
	runner
	driver
	c       AgentCfg
	max     int
	epoch   int
	window  [numDrives][]float64 // normalised metric of the last epochs
	peak    [numDrives]float64
	acc     [numDrives]float64
	focus   Drive
	started bool
}

func newB5(c AgentCfg, _ *Config) *b5 {
	return &b5{c: c, max: int(c.Value("maxOptionSteps")), epoch: int(c.Value("epochSteps"))}
}

func (a *b5) Name() string { return "B5" }

func (a *b5) Act(b *Body) (Action, Label) {
	a.acc[DValence] += b.Obs.Reward
	a.acc[DNovelty] += float64(b.Mem.Gained)
	b.Mem.Gained = 0
	if !a.started || (b.Obs.Step > 0 && b.Obs.Step%a.epoch == 0) {
		if a.started {
			a.endEpoch(b)
		}
		a.started = true
		a.focus = a.choose(b)
		a.cur = nil
	}
	if energyDeficit(b.Cfg.World, b.Obs.Energy) > a.c.Value("energyFloorDeficit") && a.focus != DEnergy {
		a.focus, a.cur = DEnergy, nil
	}
	act, name := a.runner.act(b, func() *Option { return a.driver.option(b, a.focus, a.max) })
	return act, Label{State: name, Focus: driveNames[a.focus]}
}

// endEpoch records each learning drive's metric of the epoch, scaled by its running maximum so the |ALP| of different drives compare.
func (a *b5) endEpoch(b *Body) {
	a.acc[DSkill] = max(b.Obs.Probe, 0)
	for d := DNovelty; d <= DValence; d++ {
		v := a.acc[d]
		a.peak[d] = max(a.peak[d], math.Abs(v))
		norm := 0.0
		if a.peak[d] > 0 {
			norm = v / a.peak[d]
		}
		a.window[d] = append(a.window[d], norm)
		if w := int(a.c.Value("window")); len(a.window[d]) > w {
			a.window[d] = a.window[d][len(a.window[d])-w:]
		}
		a.acc[d] = 0
	}
}

// alp is |mean of the newer half - mean of the older half| of the drive's window.
func (a *b5) alp(d Drive) float64 {
	w := a.window[d]
	if len(w) < 2 {
		return 0
	}
	h := len(w) / 2
	mean := func(s []float64) float64 {
		t := 0.0
		for _, v := range s {
			t += v
		}
		return t / float64(len(s))
	}
	return math.Abs(mean(w[len(w)-h:]) - mean(w[:h]))
}

// choose samples a learning drive with probability proportional to (|ALP| + eps)^(1/temperature).
func (a *b5) choose(b *Body) Drive {
	var wt [DValence + 1]float64
	sum := 0.0
	for d := DNovelty; d <= DValence; d++ {
		wt[d] = math.Pow(a.alp(d)+a.c.Value("alpEps"), 1/a.c.Value("temperature"))
		sum += wt[d]
	}
	x := b.Rng.Float() * sum
	for d := DNovelty; d <= DValence; d++ {
		if x < wt[d] {
			return d
		}
		x -= wt[d]
	}
	return DValence
}
