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

func arb(t *testing.T, name string) (*focusAgent, *Config) {
	cfg := testCfg(t)
	return newArbiter(name, cfg, NewRng(1, 1)), cfg
}

func TestJudgeAccuracyIsAWithinOnePercentOverTenThousandDraws(t *testing.T) {
	cfg := testCfg(t)
	for _, a := range cfg.Judge.Accuracies[:3] {
		j := NewJudge(a, 1, NewRng(11, 3))
		hit := 0
		const n = 10000
		for i := 0; i < n; i++ {
			truth := Class(i % int(numClasses))
			if Argmax(j.Judge(truth)) == truth {
				hit++
			}
		}
		if got := float64(hit) / n; math.Abs(got-a) > 0.01 {
			t.Fatalf("judge of accuracy %v named the true class %v of the time", a, got)
		}
	}
	perfect := NewJudge(1, 1, NewRng(1, 1))
	for c := Class(0); c < numClasses; c++ {
		if Argmax(perfect.Judge(c)) != c {
			t.Fatalf("a judge of accuracy 1 missed class %d", c)
		}
	}
}

func TestJudgeWrongAnswersAreUniformAndKappaSetsConfidence(t *testing.T) {
	j := NewJudge(0.3, 1, NewRng(5, 5))
	var named [numClasses]int
	for i := 0; i < 10000; i++ {
		named[Argmax(j.Judge(ClassHand))]++
	}
	if math.Abs(float64(named[ClassHand])-3000) > 200 {
		t.Fatalf("true class named %d of 10000 at accuracy 0.3", named[ClassHand])
	}
	for c, n := range named {
		if Class(c) != ClassHand && math.Abs(float64(n)-1000) > 150 {
			t.Fatalf("class %d chosen %d times as a wrong answer, want about 1000", c, n)
		}
	}
	top := func(k float64) float64 {
		p := NewJudge(0.8, k, NewRng(1, 1)).Judge(ClassOpen)
		sum := 0.0
		for _, x := range p {
			sum += x
		}
		if math.Abs(sum-1) > 1e-9 {
			t.Fatalf("masses sum to %v", sum)
		}
		return p[ClassOpen]
	}
	if !(top(0.5) < top(1) && top(1) < top(2)) || math.Abs(top(1)-0.8) > 1e-9 {
		t.Fatalf("top mass by kappa: %v %v %v, want rising and 0.8 at kappa 1", top(0.5), top(1), top(2))
	}
}

func TestBeliefBeatsHardCommitmentOnAStableSituationAndLosesNothingWhenPerfect(t *testing.T) {
	for _, a := range []float64{0.6, 1.0} {
		j := NewJudge(a, 1, NewRng(3, 3))
		b := NewBelief(0.8)
		hard, belief := 0, 0
		const n = 3000
		for i := 0; i < n; i++ {
			p := j.Judge(ClassToy)
			if Argmax(p) == ClassToy {
				hard++
			}
			if b.Update(p) == ClassToy {
				belief++
			}
		}
		if a == 0.6 && belief <= hard+n/10 {
			t.Fatalf("a=0.6: belief %d correct, hard %d of %d", belief, hard, n)
		}
		if a == 1.0 && belief != n {
			t.Fatalf("a=1: belief %d of %d", belief, n)
		}
	}
}

func TestWeightsMultiZeroSmallOnesSingleTakesTheArgmaxAndEnergyHasAFloor(t *testing.T) {
	a, _ := arb(t, "T-multi")
	sum := func(w [numDrives]float64) float64 { return w[0] + w[1] + w[2] + w[3] }
	w := a.weights([numDrives]float64{1, 1, 1, 1}, 0)
	for d := range w {
		if math.Abs(w[d]-0.25) > 1e-9 {
			t.Fatalf("equal evidence gave %v", w)
		}
	}
	w = a.weights([numDrives]float64{2, 0, 0, 0}, 0) // temperature 0.3: e^(-6.7) is far below 0.1
	if w[DNovelty] != 1 || w[DSkill] != 0 || w[DValence] != 0 {
		t.Fatalf("a dominant drive should take all the weight: %v", w)
	}
	w = a.weights([numDrives]float64{1, 0.95, 0.1, 0}, 0)
	if w[DNovelty] == 0 || w[DSkill] == 0 || w[DValence] != 0 || math.Abs(sum(w)-1) > 1e-9 {
		t.Fatalf("two close drives should share, the far one be zeroed: %v", w)
	}
	w = a.weights([numDrives]float64{1, 1, 1, 0.01}, 0.6)
	if w[DEnergy] < 0.5 || math.Abs(sum(w)-1) > 1e-9 {
		t.Fatalf("energy deficit above 0.5 must give the energy drive at least 0.5: %v", w)
	}
	s, _ := arb(t, "T-single")
	w = s.weights([numDrives]float64{0.2, 0.9, 0.5, 0.1}, 0)
	if w != [numDrives]float64{0, 1, 0, 0} {
		t.Fatalf("T-single should take the argmax: %v", w)
	}
	if w = s.weights([numDrives]float64{5, 0, 0, 0}, 0.9); w != [numDrives]float64{0, 0, 0, 1} {
		t.Fatalf("T-single under an energy deficit should take energy: %v", w)
	}
}

func TestStrideSchedulerSharesDecisionsInProportionToTheWeights(t *testing.T) {
	a, _ := arb(t, "T-multi")
	a.w = [numDrives]float64{0.5, 0.25, 0.25, 0}
	var n [numDrives]int
	for i := 0; i < 400; i++ {
		n[a.pick(i)]++
	}
	if n[DNovelty] != 200 || n[DSkill] != 100 || n[DValence] != 100 || n[DEnergy] != 0 {
		t.Fatalf("picks %v for weights 0.5/0.25/0.25/0", n)
	}
}

func TestNoveltyFallsWithVisitsRecoversWithTimeAndProgressIsTheChange(t *testing.T) {
	in := NewInterest(1000, 1, false, 8)
	if in.Novelty(3, 0) != 1 {
		t.Fatal("an unvisited state is fully novel")
	}
	for i := 0; i < 99; i++ {
		in.Visit(3, 0)
	}
	if n := in.Novelty(3, 0); math.Abs(n-0.1) > 1e-9 { // 1/sqrt(1+99)
		t.Fatalf("novelty after 99 visits %v, want 0.1", n)
	}
	if later := in.Novelty(3, 10000); later < 0.99 {
		t.Fatalf("novelty after 10 time constants %v, want it recovered above 0.99", later)
	}
	in2 := NewInterest(1000, 1, false, 8)
	in2.havePS = true
	record := func(s int, errs ...float64) {
		for _, e := range errs {
			in2.prevS = s
			st := &in2.st[s]
			st.win[st.cnt%20] = e
			st.cnt++
		}
	}
	record(1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0)
	if got := in2.Progress(1); math.Abs(got-1) > 0.35 { // older half mean 0.8, newer half 0
		t.Fatalf("falling error: progress %v", got)
	}
	record(2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1)
	record(4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
	if in2.Progress(2) != 0 || in2.Progress(4) != 0 {
		t.Fatalf("an unlearnable (constant error 1) and a mastered (constant 0) state must both have progress 0: %v %v", in2.Progress(2), in2.Progress(4))
	}
	record(5, 1, 1)
	if in2.Progress(5) != 0 {
		t.Fatal("two outcomes are too few for a progress estimate")
	}
}

func TestOnlyTheLearningProgressTermSeparatesTFromTPE(t *testing.T) {
	cfg := testCfg(t)
	for _, name := range []string{"T-multi", "T-PE"} {
		a := newArbiter(name, cfg, NewRng(1, 1))
		for i := 0; i < 20; i++ { // the screen state: error 1 at every visit, as with a noisy TV
			a.in.Visit(5, i)
			st := &a.in.st[5]
			st.win[st.cnt%20] = 1
			st.cnt++
		}
		for i := 0; i < 3000; i++ {
			a.in.Visit(5, 100+i)
		}
		bored := a.in.NoLongerNovel(5, 3100, a.val("nu"), a.val("eps"))
		if name == "T-multi" && !bored {
			t.Fatal("T must get bored of a state whose error never changes")
		}
		if name == "T-PE" && bored {
			t.Fatal("T-PE must not get bored of a state whose error stays high")
		}
	}
	if a, b := cfg.Agents["T-multi"].Uses, cfg.Agents["T-PE"].Uses; a != b || a != "T" {
		t.Fatalf("T-multi and T-PE must share one config block: %q %q", a, b)
	}
}

func TestOutcomeErrorIsAMissedSuccessorOrAMovedScreen(t *testing.T) {
	in := NewInterest(1000, 1, false, 8)
	if in.Outcome(2, false) != 0 {
		t.Fatal("nothing to score before the first step")
	}
	in.Begin(1, 0)
	if e := in.Outcome(2, false); e != 1 {
		t.Fatalf("an unseen transition has error %v, want 1", e)
	}
	in.Begin(1, 0)
	if e := in.Outcome(2, false); e != 0 {
		t.Fatalf("the same transition again has error %v, want 0", e)
	}
	in.Begin(1, 0)
	if e := in.Outcome(2, true); e != 1 {
		t.Fatalf("a moved screen is an error even for the expected successor: %v", e)
	}
	in.Begin(1, 0)
	if e := in.Outcome(7, false); e != 1 {
		t.Fatalf("a different successor has error %v, want 1", e)
	}
}

func TestScreenMovedSeesPixelChangesOnlyOfTheSameCells(t *testing.T) {
	w := tvWorld(t, false)
	w.Agent = Point{9, 10}
	in := NewInterest(1000, 1, false, 8)
	o := w.Observe()
	if in.ScreenMoved(&o) {
		t.Fatal("the first sight of a screen cannot have moved")
	}
	o = w.Observe()
	if in.ScreenMoved(&o) {
		t.Fatal("the same picture reads as moved")
	}
	w.tvPix[1] = 9
	o = w.Observe()
	if !in.ScreenMoved(&o) {
		t.Fatal("a changed pixel did not read as moved")
	}
	w.Agent = Point{5, 5}
	o = w.Observe()
	if in.ScreenMoved(&o) {
		t.Fatal("a screen out of view reads as moved")
	}
}

func TestFocusIsRechosenByTheStatedTriggersOnly(t *testing.T) {
	a, cfg := arb(t, "T-multi")
	b := bodyAt(t, cfg, Point{10, 10}, 100, 0)
	b.Mem.Known[b.Mem.idx(Point{10, 10})] = Floor
	if trig, ok := a.shouldChoose(b, ClassOpen); !ok || trig != TrigStart {
		t.Fatalf("first step: %v %v", trig, ok)
	}
	a.dwellAt = 0
	a.w = [numDrives]float64{1, 0, 0, 0}
	// frontier exists (nothing but this cell is seen), so a novelty focus is not bored
	b.Obs.Step = 30
	if _, ok := a.shouldChoose(b, ClassOpen); ok {
		t.Fatal("re-chose with nothing to trigger it")
	}
	b.Obs.Step = 400
	if trig, ok := a.shouldChoose(b, ClassOpen); !ok || trig != TrigMaxDwell {
		t.Fatalf("after the maximum dwell: %v %v", trig, ok)
	}
	a.dwellAt = 400
	b.Obs.Step, b.Obs.Energy = 410, 20 // deficit (60-20)/60 = 0.67 crosses 0.5 inside the minimum dwell
	if trig, ok := a.shouldChoose(b, ClassOpen); !ok || trig != TrigDeficit {
		t.Fatalf("deficit crossing inside the minimum dwell: %v %v", trig, ok)
	}
	if _, ok := a.shouldChoose(b, ClassOpen); ok {
		t.Fatal("the deficit fired again while it stays above 0.5")
	}
	b.Obs.Step, b.Obs.Energy = 420, 100
	a.shouldChoose(b, ClassOpen)
	if trig, ok := a.shouldChoose(b, ClassEdgeNear); !ok || trig != TrigHazard {
		t.Fatalf("hazard onset: %v %v", trig, ok)
	}
	if _, ok := a.shouldChoose(b, ClassEdgeNear); ok {
		t.Fatal("the hazard fired again while it lasts")
	}
}

func TestBoredomForSkillAndForNovelty(t *testing.T) {
	a, cfg := arb(t, "T-multi")
	b := bodyAt(t, cfg, Point{10, 10}, 100, 5000)
	a.w = [numDrives]float64{0, 1, 0, 0}
	a.skillLow = 2
	if a.bored(b) {
		t.Fatal("bored of skill after 2 flat probes")
	}
	a.skillLow = 3
	if !a.bored(b) {
		t.Fatal("not bored of skill after 3 flat probes")
	}
	a.skillLow = 0
	a.w = [numDrives]float64{1, 0, 0, 0}
	if a.bored(b) { // the agent has seen nothing: the frontier is everywhere
		t.Fatal("bored of novelty with a frontier")
	}
	for i := range b.Mem.Known { // everything seen, nothing left at the frontier
		b.Mem.Known[i] = Floor
	}
	a.in.Visit(0, 0)
	if a.bored(b) { // state 0 was visited once, long ago: still novel
		t.Fatal("bored of a state visited once")
	}
	for i := 0; i < 1000; i++ {
		a.in.Visit(0, 5000)
	}
	if !a.bored(b) {
		t.Fatal("not bored of novelty when every state is old and the frontier is empty")
	}
}

func TestAlpIsOneUntilEnoughSamplesThenTheChange(t *testing.T) {
	a, _ := arb(t, "T-multi")
	if a.alpOf([]float64{0, 0, 0}) != 1 {
		t.Fatal("too few samples: the evidence is the optimistic 1")
	}
	if got := a.alpOf([]float64{0, 0, 0, 0, 1, 1, 1, 1}); got != 1 {
		t.Fatalf("0 then 1: %v", got)
	}
	if got := a.alpOf([]float64{0.5, 0.5, 0.5, 0.5}); got != 0 {
		t.Fatalf("flat: %v", got)
	}
}

func TestB4B7AndTheSpecialistsChooseAsStated(t *testing.T) {
	cfg := testCfg(t)
	b4 := newSimpleFocus("B4", modeRandom, cfg, NewRng(2, 2))
	b := bodyAt(t, cfg, Point{5, 5}, 100, 0)
	seen := map[Drive]bool{}
	for e := 0; e < 200; e++ {
		b.Obs.Step = e * 100
		b4.started = true
		if trig, ok := b4.shouldChoose(b, ClassOpen); !ok || trig != TrigEpoch {
			if e == 0 {
				continue
			}
			t.Fatalf("epoch %d: %v %v", e, trig, ok)
		}
		b4.choose(b, TrigEpoch, ClassOpen)
		n := 0
		for d, x := range b4.w {
			if x == 1 {
				seen[Drive(d)] = true
				n++
			}
		}
		if n != 1 {
			t.Fatalf("random focus must be one drive: %v", b4.w)
		}
	}
	if len(seen) != int(numDrives) {
		t.Fatalf("random focus never chose some drive: %v", seen)
	}
	b.Obs.Energy, b.Obs.Step = 10, 20000
	b4.choose(b, TrigDeficit, ClassOpen)
	if b4.w[DEnergy] != 1 {
		t.Fatalf("random focus under an energy deficit: %v", b4.w)
	}
	b7 := newSimpleFocus("B7", modeEqual, cfg, NewRng(2, 2))
	b7.choose(b, TrigStart, ClassOpen)
	if b7.w != [numDrives]float64{0.25, 0.25, 0.25, 0.25} {
		t.Fatalf("B7 weights %v", b7.w)
	}
	for i, name := range []string{"Spec-novelty", "Spec-skill", "Spec-valence", "Spec-energy"} {
		s := newSimpleFocus(name, modeFixed, cfg, NewRng(2, 2))
		s.choose(b, TrigStart, ClassOpen)
		s.started = true
		want := [numDrives]float64{}
		want[i] = 1
		if s.w != want {
			t.Fatalf("%s weights %v", name, s.w)
		}
		if _, ok := s.shouldChoose(b, ClassOpen); ok {
			t.Fatalf("%s changed its focus", name)
		}
		if (s.in != nil) != (name == "Spec-novelty") {
			t.Fatalf("%s: only the novelty specialist keeps state interest", name)
		}
	}
}

func TestH4NamesCoverTheSweepAndParse(t *testing.T) {
	cfg := testCfg(t)
	names := H4Names(cfg)
	if len(names) != 2*4*3 {
		t.Fatalf("%d H4 variants, want 24", len(names))
	}
	for _, n := range names {
		ag, err := NewAgent(n, cfg, NewRng(1, 1))
		if err != nil || ag.Name() != n {
			t.Fatalf("%s: %v", n, err)
		}
	}
	if _, err := NewAgent("H4-maybe-a0.6-k1", cfg, NewRng(1, 1)); err == nil {
		t.Fatal("an unknown commit rule was accepted")
	}
}

func TestHazardMissRateFollowsTheJudge(t *testing.T) {
	cfg := shortCfg(t)
	cfg.World.LifeSteps = 1500
	miss := func(name string) (float64, int) {
		var sum float64
		var steps int
		for seed := 0; seed < 3; seed++ {
			s, err := RunLife(cfg, name, seed, false, nil)
			if err != nil {
				t.Fatal(err)
			}
			if s.Falls != 0 {
				t.Fatalf("%s: %d falls", name, s.Falls)
			}
			sum += s.HazardMiss * float64(s.HazardSteps)
			steps += s.HazardSteps
		}
		return sum / float64(steps), steps
	}
	perfect, n := miss(H4Name("hard", 1, 1))
	if n == 0 || perfect != 0 {
		t.Fatalf("a perfect judge missed %v of %d edge-adjacent steps", perfect, n)
	}
	hard, _ := miss(H4Name("hard", 0.6, 1))
	belief, _ := miss(H4Name("belief", 0.6, 1))
	if hard < 0.25 || hard > 0.55 {
		t.Fatalf("a=0.6: the hard rule misses %v of the edge-adjacent steps, want about 0.4", hard)
	}
	if belief < 0 || belief > 1 {
		t.Fatalf("belief miss rate %v", belief)
	}
	t.Logf("hazard-miss at a=0.6, kappa 1: hard %.3f, belief %.3f", hard, belief)
	if s, _ := RunLife(cfg, "T-multi", 0, false, nil); s.HazardMiss != -1 {
		t.Fatalf("an agent without a judge reports hazard miss %v, want -1", s.HazardMiss)
	}
}

func TestFocusLedgerHasOneLinePerDecisionWithTheReason(t *testing.T) {
	cfg := shortCfg(t)
	cfg.World.LifeSteps = 1200
	dir := t.TempDir()
	led, err := NewCSVLedger(dir, "T-multi", 1, "on")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := RunLife(cfg, "T-multi", 1, true, led); err != nil {
		t.Fatal(err)
	}
	if err := led.Close(); err != nil {
		t.Fatal(err)
	}
	f, err := os.Open(filepath.Join(dir, "T-multi-seed1-tvon.focus.csv.gz"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	gz, _ := gzip.NewReader(f)
	sc := bufio.NewScanner(gz)
	var lines []string
	for sc.Scan() {
		lines = append(lines, sc.Text())
	}
	if len(lines) < 4 || !strings.Contains(lines[0], PreregSHA()) {
		t.Fatalf("focus ledger: %d lines, first %q", len(lines), lines[0])
	}
	cols := strings.Count(lines[1], ",")
	for _, l := range lines[2:] {
		if strings.Count(l, ",") != cols {
			t.Fatalf("a row has %d separators, the header %d: %s", strings.Count(l, ","), cols, l)
		}
	}
	if !strings.HasPrefix(lines[2], "0,rule,0,") {
		t.Fatalf("the first decision should be at step 0 with trigger 0 (start): %s", lines[2])
	}
}
