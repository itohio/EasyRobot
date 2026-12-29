package main

import (
	"fmt"
	"math"
	"strings"
)

// Triggers that re-choose the focus (design 3.3).
const (
	TrigStart = iota
	TrigMaxDwell
	TrigBoredom
	TrigDeficit
	TrigHazard
	TrigEpoch // the random chooser's epoch boundary
)

// FocusRecord is one ledger line per focus decision: the evidence the chooser had, the weights it returned, why it chose, and what the previous
// focus period did to each drive's metric.
type FocusRecord struct {
	Step      int
	Chooser   string
	G, Trend  [numDrives]float64
	Since     [numDrives]int
	Owner     [numDrives]float64
	Share     [numDrives]float64
	W, Prev   [numDrives]float64
	Trigger   int
	Dominant  string
	Outcome   [numDrives]float64
	Committed string
}

type focusMode int

const (
	modeArbiter focusMode = iota
	modeRandom
	modeEqual
	modeFixed
)

// focusAgent is every agent that chooses a focus over the four drives and acts on it: the arbiter (T-multi, T-single, T-PE), random focus (B4), fixed
// equal weights (B7) and the specialists. They differ only in how the weights w are chosen.
type focusAgent struct {
	runner
	driver
	name   string
	mode   focusMode
	single bool
	max    int
	p      AgentCfg // the T block for the arbiter

	in       *Interest
	owner    [numDrives]float64
	w, prev  [numDrives]float64
	credit   [numDrives]float64
	fixed    Drive
	started  bool
	dwellAt  int
	lastTrig int

	epoch       int
	accVal      float64
	valWin      []float64
	valPeak     float64
	probes      []float64
	lastProbeN  int
	skillLow    int
	lastG       [numDrives]float64
	lastFocusAt [numDrives]int
	picks       []pickAt
	snapshot    struct{ gained, val, probe, energy float64 }
	cumGained   float64
	cumVal      float64
	prevDeficit float64
	prevHazard  bool

	judge   *Judge
	belief  *Belief
	commit  Class
	truth   Class
	records []FocusRecord
	rng     *Rng
}

type pickAt struct {
	step int
	d    Drive
}

// FocusRecords returns and clears the focus-ledger lines produced since the last call.
func (a *focusAgent) FocusRecords() []FocusRecord {
	r := a.records
	a.records = nil
	return r
}

// Judged reports the true and committed class of the step just acted on (a judge agent), for the hazard-miss rate.
func (a *focusAgent) Judged() (truth, committed Class, ok bool) {
	return a.truth, a.commit, a.judge != nil
}

func (a *focusAgent) Name() string { return a.name }

func (a *focusAgent) val(name string) float64 { return a.p.Value(name) }

// newArbiter builds T-multi, T-single or T-PE.
func newArbiter(name string, cfg *Config, rng *Rng) *focusAgent {
	own := cfg.Agents[name]
	p := cfg.Agents[own.Uses]
	a := &focusAgent{name: name, mode: modeArbiter, single: own.Mode == "single", p: p, max: int(p.Value("maxOptionSteps")), epoch: int(p.Value("epochSteps")), rng: rng}
	a.in = NewInterest(p.Value("tauR"), p.Value("lambda"), own.Flag != 0, int(p.Value("lpMinVisits")))
	a.owner = [numDrives]float64{p.Value("ownerNovelty"), p.Value("ownerSkill"), p.Value("ownerValence"), p.Value("ownerEnergy")}
	return a
}

func newSimpleFocus(name string, mode focusMode, cfg *Config, rng *Rng) *focusAgent {
	own := cfg.Agents[name]
	a := &focusAgent{name: name, mode: mode, p: own, max: int(own.Value("maxOptionSteps")), rng: rng, epoch: 100}
	if v, ok := own.Fixed["epochSteps"]; ok {
		a.epoch = int(v)
	}
	a.owner = [numDrives]float64{1, 1, 1, 1}
	if mode == modeFixed {
		a.fixed = Drive(own.Value("drive"))
		if a.fixed == DNovelty { // the novelty specialist explores by the same interest as the arbiter's novelty drive
			t := cfg.Agents["T"]
			a.in = NewInterest(t.Value("tauR"), t.Value("lambda"), false, int(t.Value("lpMinVisits")))
		}
	}
	return a
}

// withJudge makes the agent work from a judge's classes (H4).
func (a *focusAgent) withJudge(j *Judge, belief *Belief) {
	a.judge, a.belief = j, belief
}

func (a *focusAgent) classNow(b *Body) Class {
	a.truth = ObsClass(b.Obs)
	if a.judge == nil {
		a.commit = a.truth
		return a.truth
	}
	p := a.judge.Judge(a.truth)
	if a.belief != nil {
		a.commit = a.belief.Update(p)
	} else {
		a.commit = Argmax(p)
	}
	return a.commit
}

// Act implements Agent.
func (a *focusAgent) Act(b *Body) (Action, Label) {
	step := b.Obs.Step
	c := a.classNow(b)
	s := stateOf(c, b.Obs.Pos)
	a.account(b)
	reason := ""
	if a.in != nil {
		a.in.Outcome(s, a.in.ScreenMoved(b.Obs))
		a.in.Visit(s, step)
	}
	if trig, ok := a.shouldChoose(b, c); ok {
		a.choose(b, trig, c)
		reason = fmt.Sprint(trig)
		a.cur = nil
		a.credit = [numDrives]float64{}
	}
	// a committed hazard preempts the focus: the protected back-off (judge agents only; the others rely on the fall reflex)
	if a.judge != nil && c == ClassEdgeNear && (a.cur == nil || a.cur.Kind != OptBackOff || a.cur.Ended()) && canBackOff(b, Edge) {
		a.cur = &Option{Kind: OptBackOff, Away: Edge, Max: 3}
	}
	var drive Drive
	act, name := a.runner.act(b, func() *Option {
		drive = a.pick(step)
		return a.option(b, drive)
	})
	if a.cur != nil && a.in != nil {
		a.in.Begin(s, int(a.cur.Kind))
	}
	lab := Label{State: name, Focus: a.focusLabel(), Reason: reason}
	if a.judge != nil {
		lab.Truth, lab.Committed, lab.Judged = a.truth, a.commit, true
	}
	return act, lab
}

func (a *focusAgent) focusLabel() string {
	best := Drive(0)
	for d := Drive(1); d < numDrives; d++ {
		if a.w[d] > a.w[best] {
			best = d
		}
	}
	return driveNames[best]
}

// account folds the step's evidence in: epoch returns, probes, and cumulative gains for the focus ledger.
func (a *focusAgent) account(b *Body) {
	a.accVal += b.Obs.Reward
	a.cumVal += b.Obs.Reward
	a.cumGained += float64(b.Mem.Gained)
	b.Mem.Gained = 0
	if n := b.Obs.ProbeN; n > a.lastProbeN {
		a.lastProbeN = n
		a.probes = append(a.probes, max(b.Obs.Probe, 0))
		if a.alpOf(a.probes) < a.eps() {
			a.skillLow++
		} else {
			a.skillLow = 0
		}
	}
	if b.Obs.Step > 0 && b.Obs.Step%a.epoch == 0 {
		a.valPeak = max(a.valPeak, math.Abs(a.accVal))
		v := 0.0
		if a.valPeak > 0 {
			v = a.accVal / a.valPeak
		}
		a.valWin = append(a.valWin, v)
		a.accVal = 0
	}
}

func (a *focusAgent) eps() float64 {
	if a.mode != modeArbiter {
		return 0
	}
	return a.val("eps")
}

// alpOf is the absolute learning progress of the last alpWindow values: |newer half mean - older half mean|, 1 until alpMinSamples exist.
func (a *focusAgent) alpOf(v []float64) float64 {
	if a.mode != modeArbiter {
		return 1
	}
	if len(v) < int(a.val("alpMinSamples")) {
		return 1
	}
	if w := int(a.val("alpWindow")); len(v) > w {
		v = v[len(v)-w:]
	}
	h := len(v) / 2
	return math.Abs(mean(v[len(v)-h:]) - mean(v[:h]))
}

// evidence returns the evidence g_d of each drive now.
func (a *focusAgent) evidence(b *Body) [numDrives]float64 {
	var g [numDrives]float64
	g[DNovelty] = a.noveltyEvidence(b)
	g[DSkill] = a.alpOf(a.probes)
	g[DValence] = a.alpOf(a.valWin)
	g[DEnergy] = energyDeficit(b.Cfg.World, b.Obs.Energy)
	return g
}

// noveltyEvidence is the largest interest over the states seen so far and the unexplored frontier (interest 1).
func (a *focusAgent) noveltyEvidence(b *Body) float64 {
	best := 0.0
	if _, _, ok := b.Mem.stepToward(b.Obs.Pos, b.Mem.frontier); ok {
		best = 1
	}
	if _, v := a.in.Best(b.Obs.Step); v > best {
		best = v
	}
	return best
}

// shouldChoose reports whether the focus must be chosen now and the trigger.
func (a *focusAgent) shouldChoose(b *Body, c Class) (int, bool) {
	step := b.Obs.Step
	defer func() {
		a.prevDeficit = energyDeficit(b.Cfg.World, b.Obs.Energy)
		a.prevHazard = c == ClassEdgeNear
	}()
	if !a.started {
		a.started = true
		return TrigStart, true
	}
	switch a.mode {
	case modeEqual, modeFixed:
		return 0, false
	case modeRandom:
		if step%a.epoch == 0 {
			return TrigEpoch, true
		}
		if d := energyDeficit(b.Cfg.World, b.Obs.Energy); d > a.p.Value("energyFloorDeficit") && a.prevDeficit <= a.p.Value("energyFloorDeficit") {
			return TrigDeficit, true
		}
		return 0, false
	}
	floor := a.val("energyFloorDeficit")
	if d := energyDeficit(b.Cfg.World, b.Obs.Energy); d > floor && a.prevDeficit <= floor {
		return TrigDeficit, true
	}
	if c == ClassEdgeNear && !a.prevHazard {
		return TrigHazard, true
	}
	if step-a.dwellAt < int(a.val("minDwell")) {
		return 0, false
	}
	if step-a.dwellAt >= int(a.val("maxDwell")) {
		return TrigMaxDwell, true
	}
	if a.bored(b) {
		return TrigBoredom, true
	}
	return 0, false
}

// bored: a skill focus whose progress has stayed below eps for boredomProbes probes, or a novelty focus with nothing left that is novel.
func (a *focusAgent) bored(b *Body) bool {
	if a.w[DSkill] > 0 && a.skillLow >= int(a.val("boredomProbes")) {
		return true
	}
	if a.w[DNovelty] > 0 {
		if _, _, ok := b.Mem.stepToward(b.Obs.Pos, b.Mem.frontier); ok {
			return false
		}
		for s := 0; s < numStates; s++ {
			if a.in.Seen(s) && !a.in.NoLongerNovel(s, b.Obs.Step, a.val("nu"), a.val("eps")) {
				return false
			}
		}
		return true
	}
	return false
}

// choose picks the weights and writes the ledger line.
func (a *focusAgent) choose(b *Body, trig int, c Class) {
	step := b.Obs.Step
	rec := FocusRecord{Step: step, Chooser: "rule", Trigger: trig, Prev: a.w, Owner: a.owner, Committed: c.Name()}
	var g [numDrives]float64 // only the arbiter weighs evidence; the others need the energy deficit alone
	if a.mode == modeArbiter {
		g = a.evidence(b)
	} else {
		g[DEnergy] = energyDeficit(b.Cfg.World, b.Obs.Energy)
	}
	deficit := g[DEnergy]
	switch a.mode {
	case modeArbiter:
		var u [numDrives]float64
		for d := range u {
			u[d] = a.owner[d] * (g[d] + a.val("gFloor"))
		}
		a.w = a.weights(u, deficit)
		rec.G = g
		best := Drive(0)
		for d := Drive(1); d < numDrives; d++ {
			if u[d] > u[best] {
				best = d
			}
		}
		rec.Dominant = driveNames[best]
	case modeRandom:
		a.w = [numDrives]float64{}
		d := Drive(a.rng.Intn(int(numDrives)))
		if deficit > a.p.Value("energyFloorDeficit") {
			d = DEnergy
		}
		a.w[d] = 1
		rec.Chooser = "random"
	case modeEqual:
		a.w = [numDrives]float64{0.25, 0.25, 0.25, 0.25}
		rec.Chooser = "equal"
	case modeFixed:
		a.w = [numDrives]float64{}
		a.w[a.fixed] = 1
		rec.Chooser = "fixed"
	}
	rec.W = a.w
	for d := Drive(0); d < numDrives; d++ {
		rec.Trend[d] = g[d] - a.lastG[d]
		rec.Since[d] = step - a.lastFocusAt[d]
		if a.w[d] >= 0.1 {
			a.lastFocusAt[d] = step
		}
		rec.Share[d] = a.share(d, step)
	}
	a.lastG = g
	snap := [numDrives]float64{a.cumGained, max(b.Obs.Probe, 0), a.cumVal, b.Obs.Energy}
	prev := [numDrives]float64{a.snapshot.gained, a.snapshot.probe, a.snapshot.val, a.snapshot.energy}
	for d := range rec.Outcome {
		rec.Outcome[d] = snap[d] - prev[d]
	}
	a.snapshot.gained, a.snapshot.probe, a.snapshot.val, a.snapshot.energy = snap[0], snap[1], snap[2], snap[3]
	a.dwellAt = step
	a.records = append(a.records, rec)
}

// share is the fraction of the picks of the last 1,000 steps that went to the drive.
func (a *focusAgent) share(d Drive, step int) float64 {
	n, k := 0, 0
	for _, p := range a.picks {
		if step-p.step <= 1000 {
			n++
			if p.d == d {
				k++
			}
		}
	}
	if n == 0 {
		return 0
	}
	return float64(k) / float64(n)
}

// weights turns the utilities into the weights: softmax over temperature with the small ones zeroed (several foci), or the argmax (one focus), and
// the energy floor.
func (a *focusAgent) weights(u [numDrives]float64, deficit float64) [numDrives]float64 {
	var w [numDrives]float64
	if a.single {
		best := Drive(0)
		for d := Drive(1); d < numDrives; d++ {
			if u[d] > u[best] {
				best = d
			}
		}
		w[best] = 1
	} else {
		sum := 0.0
		mx := math.Inf(-1)
		for _, x := range u {
			mx = max(mx, x)
		}
		for d := range w {
			w[d] = math.Exp((u[d] - mx) / a.val("temperature"))
			sum += w[d]
		}
		kept := 0.0
		for d := range w {
			w[d] /= sum
			if w[d] < a.val("minWeight") {
				w[d] = 0
			}
			kept += w[d]
		}
		for d := range w {
			w[d] /= kept
		}
	}
	if deficit > a.val("energyFloorDeficit") {
		if a.single {
			w = [numDrives]float64{}
			w[DEnergy] = 1
		} else if w[DEnergy] < a.val("energyFloorWeight") {
			floor := a.val("energyFloorWeight")
			others := 1 - w[DEnergy]
			for d := range w {
				switch {
				case Drive(d) == DEnergy:
					w[d] = floor
				case others > 0:
					w[d] *= (1 - floor) / others
				default:
					w[d] = (1 - floor) / float64(numDrives-1)
				}
			}
		}
	}
	return w
}

// pick is the stride scheduler: each decision adds the weights to the credits and serves the largest, so foci share the options in proportion to w.
func (a *focusAgent) pick(step int) Drive {
	best := Drive(0)
	for d := Drive(0); d < numDrives; d++ {
		a.credit[d] += a.w[d]
		if a.credit[d] > a.credit[best] {
			best = d
		}
	}
	a.credit[best]--
	a.picks = append(a.picks, pickAt{step, best})
	if len(a.picks) > 400 {
		a.picks = a.picks[len(a.picks)-200:]
	}
	return best
}

// option is the drive's option; the arbiter's novelty goes to the state of highest interest.
func (a *focusAgent) option(b *Body, d Drive) *Option {
	if a.in != nil && d == DNovelty {
		if s, v := a.in.Best(b.Obs.Step); s >= 0 {
			_, _, frontier := b.Mem.stepToward(b.Obs.Pos, b.Mem.frontier)
			if !frontier || v > 1 {
				return &Option{Kind: OptGoToState, State: s, Max: a.max}
			}
		}
	}
	return a.driver.option(b, d, a.max)
}

// NewFocusAgent builds the step-2a agents by name.
func newFocusAgent(name string, cfg *Config, rng *Rng) (Agent, bool) {
	switch name {
	case "T-multi", "T-single", "T-PE":
		return newArbiter(name, cfg, rng), true
	case "B4":
		return newSimpleFocus(name, modeRandom, cfg, rng), true
	case "B7":
		return newSimpleFocus(name, modeEqual, cfg, rng), true
	case "Spec-novelty", "Spec-skill", "Spec-valence", "Spec-energy":
		return newSimpleFocus(name, modeFixed, cfg, rng), true
	}
	return nil, false
}

// H4Name names the H4 variant that commits by rule (belief or hard) with a judge of accuracy a and confidence exponent kappa.
func H4Name(rule string, a, kappa float64) string {
	return fmt.Sprintf("H4-%s-a%g-k%g", rule, a, kappa)
}

// H4Names lists the H4 sweep of configs.json: every accuracy, kappa and commit rule.
func H4Names(cfg *Config) []string {
	var out []string
	for _, rule := range cfg.Judge.Commit {
		for _, a := range cfg.Judge.Accuracies {
			for _, k := range cfg.Judge.Kappas {
				out = append(out, H4Name(rule, a, k))
			}
		}
	}
	return out
}

// newH4 builds T-multi working from a noise-controlled judge's classes.
func newH4(name string, cfg *Config, rng *Rng) (Agent, error) {
	var rule string
	var a, k float64
	if _, err := fmt.Sscanf(strings.Replace(name, "-", " ", -1), "H4 %s a%g k%g", &rule, &a, &k); err != nil || (rule != "belief" && rule != "hard") {
		return nil, fmt.Errorf("bad H4 agent name %q", name)
	}
	ag := newArbiter("T-multi", cfg, rng)
	ag.name = name
	var belief *Belief
	if rule == "belief" {
		belief = NewBelief(cfg.Judge.BeliefStay)
	}
	ag.withJudge(NewJudge(a, k, NewRng(rng.Next(), 7)), belief)
	return ag, nil
}
