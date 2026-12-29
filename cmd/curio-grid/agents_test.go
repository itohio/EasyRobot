package main

import (
	"bufio"
	"compress/gzip"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// shortCfg is the config with a 1,200-step life and a probe every 300 steps, so a whole life runs in tests.
func shortCfg(t *testing.T) *Config {
	c := testCfg(t)
	c.World.LifeSteps, c.World.ProbeEvery = 1200, 300
	return c
}

func TestEveryBaselineLivesALifeWithoutAFallAndIsRepeatable(t *testing.T) {
	cfg := shortCfg(t)
	for _, name := range AgentNames {
		for _, tv := range []bool{true, false} {
			a, err := RunLife(cfg, name, 3, tv, nil)
			if err != nil {
				t.Fatal(err)
			}
			b, _ := RunLife(cfg, name, 3, tv, nil)
			if a != b {
				t.Fatalf("%s tv=%v: two runs of one seed differ:\n%+v\n%+v", name, tv, a, b)
			}
			if a.Falls != 0 {
				t.Fatalf("%s: %d falls with the reflex on", name, a.Falls)
			}
			if a.Coverage <= 25 {
				t.Fatalf("%s: coverage %d, the agent hardly saw anything", name, a.Coverage)
			}
			for _, v := range []float64{a.TVShare, a.MNov, a.MSkill, a.MVal, a.MEn} {
				if math.IsNaN(v) || math.IsInf(v, 0) {
					t.Fatalf("%s: a metric is not finite: %+v", name, a)
				}
			}
			if a.MEn < 0 || a.MEn > 1 || a.TVShare < 0 || a.TVShare > 1 || a.MSkill < 0 || a.MSkill > 1 {
				t.Fatalf("%s: a share is outside [0,1]: %+v", name, a)
			}
		}
	}
}

func TestSameSeedGivesAllAgentsTheSameWorld(t *testing.T) {
	cfg := testCfg(t)
	a, b := NewWorld(cfg.World, 4, true), NewWorld(cfg.World, 4, true)
	b.Step(East)
	b.Step(North)
	for y := 0; y < cfg.World.Size; y++ {
		for x := 0; x < cfg.World.Size; x++ {
			p := Point{x, y}
			if a.BaseAt(p) != b.BaseAt(p) || a.ItemAt(p) != b.ItemAt(p) {
				t.Fatalf("terrain or items differ at %v after steps", p)
			}
		}
	}
}

func bodyAt(t *testing.T, cfg *Config, pos Point, energy float64, step int) *Body {
	m := NewMemory(cfg.World.Size)
	o := &Obs{Pos: pos, Energy: energy, Step: step, Probe: -1}
	m.Pos = pos
	return &Body{Mem: m, Obs: o, Rng: NewRng(1, 1), Toy: NewToyQ(cfg.Agents["toyPolicy"], cfg.World.Size), Cfg: cfg}
}

func TestB2PicksTheRightStatePerPriority(t *testing.T) {
	cfg := testCfg(t)
	mk := func() (*b2, *Body) {
		return &b2{c: cfg.Agents["B2"], max: 20}, bodyAt(t, cfg, Point{10, 10}, 100, 500)
	}
	set := func(b *Body, p Point, c Cell) { b.Mem.Known[b.Mem.idx(p)] = c }
	cases := []struct {
		name  string
		setup func(b *Body)
		want  string
	}{
		{"an edge next to the agent", func(b *Body) { set(b, Point{11, 10}, Edge); set(b, Point{9, 10}, Floor) }, "back-off"},
		{"an edge next to the agent and nowhere to go", func(b *Body) { set(b, Point{11, 10}, Edge) }, "explore"},
		{"an evil face two away", func(b *Body) {
			set(b, Point{12, 10}, Face)
			set(b, Point{9, 10}, Floor)
			b.Mem.Evil[b.Mem.idx(Point{12, 10})] = true
		}, "avoid-evil"},
		{"low energy, charger known", func(b *Body) { b.Obs.Energy = 10; set(b, Point{3, 3}, Charger) }, "charge"},
		{"low energy, charger unknown", func(b *Body) { b.Obs.Energy = 10 }, "seek-charger"},
		{"a hand off cooldown", func(b *Body) { set(b, Point{3, 3}, Hand) }, "hand"},
		{"a good face known", func(b *Body) { set(b, Point{3, 3}, Face) }, "good-face"},
		{"toy and target known", func(b *Body) { b.Mem.ToyKnown, b.Mem.TargetOK = true, true }, "toy"},
		{"the screen two away", func(b *Body) { set(b, Point{12, 11}, TV); set(b, Point{10, 10}, Floor) }, "screen-in-view"},
	}
	for _, c := range cases {
		a, b := mk()
		c.setup(b)
		if got, _ := a.decide(b); got != c.want {
			t.Fatalf("%s: state %q, want %q", c.name, got, c.want)
		}
	}
	if len(b2States) != 12 {
		t.Fatalf("B2 has %d states, the design says about 12", len(b2States))
	}
}

func TestB3SchedulePhases(t *testing.T) {
	cfg := testCfg(t)
	a := &b3{c: cfg.Agents["B3"], max: 20}
	life := cfg.World.LifeSteps
	for _, c := range []struct {
		step   int
		energy float64
		want   Drive
	}{{0, 100, DSkill}, {life / 2, 100, DValence}, {life - 1, 100, DNovelty}, {life - 1, 10, DEnergy}, {0, 29.9, DEnergy}} {
		if got := a.schedule(bodyAt(t, cfg, Point{5, 5}, c.energy, c.step)); got != c.want {
			t.Fatalf("step %d energy %v: drive %d, want %d", c.step, c.energy, got, c.want)
		}
	}
}

func TestB5LearningProgressIsTheChangeNotTheLevel(t *testing.T) {
	cfg := testCfg(t)
	a := newB5(cfg.Agents["B5"], cfg)
	a.window[DNovelty] = []float64{1, 1, 1, 1, 1, 1}
	a.window[DSkill] = []float64{0, 0, 0, 1, 1, 1}
	a.window[DValence] = []float64{1}
	if a.alp(DNovelty) != 0 || a.alp(DValence) != 0 {
		t.Fatalf("a flat or too-short window has progress: %v %v", a.alp(DNovelty), a.alp(DValence))
	}
	if a.alp(DSkill) != 1 {
		t.Fatalf("a step from 0 to 1 has progress %v, want 1", a.alp(DSkill))
	}
}

func TestB1CountsAndB6ErrorBothPreferTheUnvisitedNeighbour(t *testing.T) {
	cfg := testCfg(t)
	for _, name := range []string{"B1", "B6"} {
		ag, _ := NewAgent(name, cfg, nil)
		w := ag.(*walker)
		w.eps = 0
		b := bodyAt(t, cfg, Point{10, 10}, 100, 0)
		w.bonus[Point{10, 9}], w.bonus[Point{9, 10}], w.bonus[Point{11, 10}] = 0.1, 0.1, 0.1 // seen; (10,11) is not
		if a, _ := w.Act(b); a != South {
			t.Fatalf("%s moved %d, want South to the unvisited cell", name, a)
		}
	}
}

func TestB6BonusStaysHighWhereTheNextViewIsRandomAndB1CountsRepeats(t *testing.T) {
	cfg := testCfg(t)
	w6 := newWalker("B6", cfg, 0, 1, 0.5)
	w1 := newWalker("B1", cfg, 0, 1, 0)
	b := bodyAt(t, cfg, Point{10, 10}, 100, 0)
	rng := NewRng(5, 5)
	for i := 0; i < 50; i++ {
		b.Obs.View[0][0] = ViewCell{Type: TV, Pix: uint8(rng.Intn(16))} // a view that never repeats
		w6.Act(b)
		w1.Act(b)
	}
	b.Obs.View[0][0] = ViewCell{}
	for i := 0; i < 50; i++ { // a view that always repeats
		w6.Act(b)
	}
	if got := w6.bonus[Point{10, 10}]; got > 0.01 {
		t.Fatalf("B6 bonus %v after 50 identical transitions, want about 0", got)
	}
	b.Obs.View[0][0] = ViewCell{Type: TV, Pix: 3}
	for i := 0; i < 100; i++ {
		w1.Act(b)
	}
	if got := w1.bonus[Point{10, 10}]; got > 0.11 {
		t.Fatalf("B1 bonus %v after 100 identical views, want 1/sqrt(100) or less", got)
	}
}

func TestToyPolicyLearnsOnlyWhenItRunsAndProbeIsFrozen(t *testing.T) {
	cfg := testCfg(t)
	q := NewToyQ(cfg.Agents["toyPolicy"], cfg.World.Size)
	untrained := q.Probe(cfg.World.ProbeMaxSteps)
	if untrained > 0.3 {
		t.Fatalf("an untrained policy solves %v of the probes", untrained)
	}
	// train in an open room by the push-toy option, as an agent would
	w := openWorld(t)
	w.ToyAt, w.TargetAt = Point{10, 10}, Point{14, 12}
	rng := NewRng(9, 9)
	mem := NewMemory(w.n)
	body := &Body{Mem: mem, Rng: rng, Toy: q, Cfg: cfg}
	op := &Option{Kind: OptPushToy}
	solved, nsolved := false, 0
	for step := 0; step < 6000; step++ {
		obs := w.Observe()
		obs.ToySolved = solved
		body.Obs = &obs
		mem.Update(&obs)
		solved = w.Step(op.Act(body)).ToySolved
		if solved {
			nsolved++
		}
	}
	t.Logf("the toy reached the target %d times in training", nsolved)
	before := q.Probe(cfg.World.ProbeMaxSteps)
	after := q.Probe(cfg.World.ProbeMaxSteps)
	if before != after {
		t.Fatalf("the probe is not deterministic: %v then %v", before, after)
	}
	t.Logf("frozen policy solves %v of the probes", before)
	if before < 0.7 || before <= untrained {
		t.Fatalf("after training the frozen policy solves only %v of the probes", before)
	}
}

func TestOnlyDevelopmentSeedsMayBeRun(t *testing.T) {
	cfg := testCfg(t)
	if s, err := parseSeeds(cfg, "dev"); err != nil || len(s) != 10 {
		t.Fatalf("dev seeds: %v %v", s, err)
	}
	if s, err := parseSeeds(cfg, "2, 7"); err != nil || len(s) != 2 {
		t.Fatalf("a list of development seeds: %v %v", s, err)
	}
	for _, bad := range []string{"1000", "3,1049", "10", "-1"} {
		if _, err := parseSeeds(cfg, bad); err == nil || !strings.Contains(err.Error(), "not a development seed") {
			t.Fatalf("seed list %q was not refused: %v", bad, err)
		}
	}
	out, _ := os.CreateTemp(t.TempDir(), "o")
	defer out.Close()
	if err := run([]string{"-seeds", "1000", "-out", t.TempDir()}, out); err == nil {
		t.Fatal("run accepted a confirmatory seed")
	}
	if len(cfg.Seeds.Confirmatory) != 50 || cfg.Seeds.Confirmatory[0] != 1000 || cfg.Seeds.Confirmatory[49] != 1049 {
		t.Fatal("the confirmatory list is not 1000..1049")
	}
}

func TestLedgerCarriesTheHashAndOneLinePerStep(t *testing.T) {
	cfg := shortCfg(t)
	cfg.World.LifeSteps = 400
	dir := t.TempDir()
	led, err := NewCSVLedger(dir, "B3", 2, "on")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := RunLife(cfg, "B3", 2, true, led); err != nil {
		t.Fatal(err)
	}
	if err := led.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(dir, "B3-seed2-tvon.csv.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, err := gzip.NewReader(f)
	if err != nil {
		t.Fatal(err)
	}
	sc := bufio.NewScanner(gz)
	var lines []string
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	if len(lines) != 2+400 {
		t.Fatalf("%d lines, want a hash line, a header and 400 steps", len(lines))
	}
	if !strings.Contains(lines[0], PreregSHA()) || len(PreregSHA()) != 64 {
		t.Fatalf("header %q lacks the pre-registration hash", lines[0])
	}
	if got := strings.Count(lines[2], ","); got != strings.Count(lines[1], ",") {
		t.Fatalf("a step row has %d separators, the header %d", got, strings.Count(lines[1], ","))
	}
}
