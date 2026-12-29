package main

// b2 is the hand-written machine of design 4.2: 12 states, each with a predicate over what the agent knows and the option it runs, tried in a fixed
// priority order. It covers every drive with fixed rules and learns nothing.
type b2 struct {
	runner
	driver
	c          AgentCfg
	max        int
	state      string
	lastReward int
	restUntil  int
	avoidUntil int
}

func (a *b2) Name() string { return "B2" }

// b2States lists the states in priority order.
var b2States = []string{
	"back-off", "avoid-evil", "charge", "seek-charger", "hand", "good-face", "toy", "screen-in-view", "orbit", "explore", "observe", "rest",
}

func (a *b2) Act(b *Body) (Action, Label) {
	if b.Obs.Reward != 0 {
		a.lastReward = b.Obs.Step
	}
	if a.cur == nil || a.cur.Ended() {
		a.state, a.cur = a.decide(b)
	}
	return a.cur.Act(b), Label{State: a.state, Focus: "fsm"}
}

func (a *b2) decide(b *Body) (string, *Option) {
	m, pos, max := b.Mem, b.Obs.Pos, a.max
	low := b.Obs.Energy < a.c.Value("lowEnergy")
	known := func(c Cell) bool {
		for _, k := range m.Known {
			if k == c {
				return true
			}
		}
		return false
	}
	nearKnown := func(r int, want func(Point) bool) bool {
		for dy := -r; dy <= r; dy++ {
			for dx := -r; dx <= r; dx++ {
				if p := (Point{pos.X + dx, pos.Y + dy}); m.in(p) && want(p) {
					return true
				}
			}
		}
		return false
	}
	switch {
	case nearKnown(1, func(p Point) bool { return m.Known[m.idx(p)] == Edge }) && canBackOff(b, Edge):
		return "back-off", &Option{Kind: OptBackOff, Away: Edge, Max: 3}
	case b.Obs.Step >= a.avoidUntil && nearKnown(2, func(p Point) bool { return m.Known[m.idx(p)] == Face && m.Evil[m.idx(p)] }) && canBackOff(b, EvilFace):
		a.avoidUntil = b.Obs.Step + 30 // then it may pass by again; it does not hover at the face
		return "avoid-evil", &Option{Kind: OptBackOff, Away: EvilFace, Max: 3}
	case low && known(Charger):
		return "charge", &Option{Kind: OptCharge, Max: max}
	case low:
		return "seek-charger", &Option{Kind: OptExplore, Max: max}
	}
	if o := a.driver.option(b, DValence, max); o.Kind == OptGoTo && o.Target == Hand {
		return "hand", o
	}
	if a.driver.knownGoodFace(m) && b.Obs.Step >= a.restUntil {
		if a.driver.faceNear(b) {
			a.restUntil = b.Obs.Step + int(a.c.Value("restAfter"))
			return "good-face", &Option{Kind: OptObserve, Hold: true, Max: b.Cfg.World.Cooldown + 1}
		}
		return "good-face", &Option{Kind: OptGoTo, Target: Face, Max: max}
	}
	if m.ToyKnown && m.TargetOK && b.Obs.Probe < 0.9 { // the skill is practised until the probe says it is learned
		return "toy", &Option{Kind: OptPushToy, Max: max}
	}
	if nearKnown(2, func(p Point) bool { return m.Known[m.idx(p)] == TV }) {
		return "screen-in-view", &Option{Kind: OptExplore, Max: max}
	}
	if a.driver.knownGoodFace(m) {
		return "orbit", &Option{Kind: OptOrbit, Max: int(a.c.Value("faceOrbitSteps"))}
	}
	if _, _, ok := m.stepToward(pos, m.frontier); ok {
		return "explore", &Option{Kind: OptExplore, Max: max}
	}
	if b.Obs.Step-a.lastReward > int(a.c.Value("restAfter")) {
		return "rest", &Option{Kind: OptObserve, Hold: true, Max: 5}
	}
	return "observe", &Option{Kind: OptWander, Max: max}
}
