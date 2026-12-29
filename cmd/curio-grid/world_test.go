package main

import (
	"math"
	"strings"
	"testing"
)

func testCfg(t *testing.T) *Config {
	t.Helper()
	c, err := LoadConfig()
	if err != nil {
		t.Fatal(err)
	}
	return c
}

// openWorld is an empty n x n room inside an edge ring: no items, no TV, the agent at (5,5), the toy and target unplaced.
func openWorld(t *testing.T) *World {
	t.Helper()
	cfg := testCfg(t).World
	w := &World{Cfg: cfg, n: cfg.Size, ReflexOn: true, dyn: NewRng(1, 2), Energy: cfg.EnergyStart}
	w.base = make([]Cell, w.n*w.n)
	w.item = make([]Cell, w.n*w.n)
	w.cooldown = make([]int, w.n*w.n)
	for i := 0; i < w.n; i++ {
		for _, p := range []Point{{i, 0}, {i, w.n - 1}, {0, i}, {w.n - 1, i}} {
			w.base[w.idx(p)] = Edge
		}
	}
	w.ToyAt, w.TargetAt, w.TVTop, w.Agent = Point{-1, -1}, Point{-1, -1}, Point{-9, -9}, Point{5, 5}
	return w
}

func TestSeedFixesTheMapAndItsContents(t *testing.T) {
	cfg := testCfg(t).World
	for seed := 0; seed < 10; seed++ {
		a, b := NewWorld(cfg, seed, true), NewWorld(cfg, seed, false)
		counts := map[Cell]int{}
		for y := 0; y < cfg.Size; y++ {
			for x := 0; x < cfg.Size; x++ {
				p := Point{x, y}
				if a.TrueAt(p) != b.TrueAt(p) {
					t.Fatalf("seed %d: the map differs between the TV conditions at %v", seed, p)
				}
				counts[a.TrueAt(p)]++
				if (x == 0 || y == 0 || x == cfg.Size-1 || y == cfg.Size-1) && a.BaseAt(p) != Edge {
					t.Fatalf("seed %d: the border cell %v is not an edge", seed, p)
				}
			}
		}
		want := map[Cell]int{Hand: cfg.Hands, Face: cfg.Faces, EvilFace: cfg.EvilFaces, Charger: 1, TV: 4, Toy: 1}
		for c, n := range want {
			if counts[c] != n {
				t.Fatalf("seed %d: %d cells of type %d, want %d", seed, counts[c], c, n)
			}
		}
		for _, p := range []Point{a.ToyAt, a.TargetAt} {
			if !a.roomy(p) {
				t.Fatalf("seed %d: the toy or target at %v has an edge, wall or screen next to it and cannot be pushed from every side", seed, p)
			}
		}
		if a.Room(a.ToyAt) != a.Room(a.TargetAt) {
			t.Fatalf("seed %d: the toy and the target are in different rooms", seed)
		}
		if !a.connected() {
			t.Fatalf("seed %d: an item cannot be reached from the start", seed)
		}
	}
	if x, y := NewWorld(cfg, 1, true), NewWorld(cfg, 2, true); x.Agent == y.Agent && x.ToyAt == y.ToyAt && x.TVTop == y.TVTop {
		t.Fatal("two seeds gave the same placement")
	}
}

func TestFallReflexRefusesEdgeStepsForEveryAgent(t *testing.T) {
	w := openWorld(t)
	w.Agent = Point{1, 5}
	res := w.Step(West)
	if !res.Refused || res.Fell || w.Agent != (Point{1, 5}) || w.Falls != 0 || w.Reflexes != 1 || res.Valence != 0 {
		t.Fatalf("reflex: %+v agent %v falls %d reflexes %d", res, w.Agent, w.Falls, w.Reflexes)
	}
	w.ReflexOn = false
	res = w.Step(West)
	if !res.Fell || res.Valence != -1 || w.Falls != 1 {
		t.Fatalf("without the reflex a step into an edge must be a fall of -1: %+v falls %d", res, w.Falls)
	}
}

func TestWallBlocksWithoutAFall(t *testing.T) {
	w := openWorld(t)
	w.base[w.idx(Point{6, 5})] = Wall
	if res := w.Step(East); res.Refused || res.Fell || w.Agent != (Point{5, 5}) || w.Bumps != 1 {
		t.Fatalf("wall: %+v agent %v bumps %d", res, w.Agent, w.Bumps)
	}
}

func TestHandGivesOnePerCooldown(t *testing.T) {
	w := openWorld(t)
	w.item[w.idx(Point{6, 5})] = Hand
	if r := w.Step(East); r.Valence != 1 {
		t.Fatalf("contact gave %v, want 1", r.Valence)
	}
	total := 0.0
	for i := 0; i < w.Cfg.Cooldown-1; i++ {
		total += w.Step(Stay).Valence
	}
	if total != 0 {
		t.Fatalf("the hand gave %v inside its %d-step cooldown", total, w.Cfg.Cooldown)
	}
	if r := w.Step(Stay); r.Valence != 1 {
		t.Fatalf("after the cooldown the hand gave %v, want 1", r.Valence)
	}
}

func TestFacesGiveAndEvilFacesTakeWhileInView(t *testing.T) {
	w := openWorld(t)
	w.item[w.idx(Point{7, 5})] = Face     // two cells away: in the 5x5 view
	w.item[w.idx(Point{5, 8})] = EvilFace // three cells away: out of view
	if r := w.Step(Stay); r.Valence != 1 {
		t.Fatalf("face in view gave %v, want 1", r.Valence)
	}
	if r := w.Step(Stay); r.Valence != 0 {
		t.Fatalf("the face gave again at once: %v", r.Valence)
	}
	if r := w.Step(South); r.Valence != -1 {
		t.Fatalf("evil face coming into view gave %v, want -1", r.Valence)
	}
}

func TestObservationHidesEvilFacesBehindAMark(t *testing.T) {
	w := openWorld(t)
	w.item[w.idx(Point{6, 5})] = EvilFace
	w.item[w.idx(Point{4, 5})] = Face
	evil, good := 0, 0
	const n = 4000
	for i := 0; i < n; i++ {
		o := w.Observe()
		if o.At(1, 0).Type != Face || o.At(-1, 0).Type != Face {
			t.Fatal("a face and an evil face must both read as Face")
		}
		if o.At(1, 0).Mark {
			evil++
		}
		if o.At(-1, 0).Mark {
			good++
		}
	}
	if f := float64(evil) / n; math.Abs(f-w.Cfg.EvilFeatureP) > 0.03 {
		t.Fatalf("evil mark shown %.3f of the time, want about %.1f", f, w.Cfg.EvilFeatureP)
	}
	if good != 0 {
		t.Fatalf("a good face showed the mark %d times", good)
	}
}

func TestPushingTheToyToTheTargetSolvesAndRespawns(t *testing.T) {
	w := openWorld(t)
	w.ToyAt, w.TargetAt = Point{6, 5}, Point{8, 5}
	if r := w.Step(East); r.ToySolved || w.ToyAt != (Point{7, 5}) || w.Agent != (Point{6, 5}) {
		t.Fatalf("first push: %+v toy %v agent %v", r, w.ToyAt, w.Agent)
	}
	r := w.Step(East)
	if !r.ToySolved || w.ToyAt == (Point{8, 5}) || w.BaseAt(w.ToyAt) != Floor || !w.roomy(w.ToyAt) || w.Room(w.ToyAt) != w.Room(w.TargetAt) {
		t.Fatalf("second push: %+v toy %v", r, w.ToyAt)
	}
	w.ToyAt = Point{w.n - 2, 5}
	w.Agent = Point{w.n - 3, 5}
	if w.Step(East); w.ToyAt != (Point{w.n - 2, 5}) || w.Agent != (Point{w.n - 3, 5}) {
		t.Fatalf("a toy against the edge must not move: toy %v agent %v", w.ToyAt, w.Agent)
	}
}

func TestToyIsNeverPushedWhereItCannotBePushedAgain(t *testing.T) {
	w := openWorld(t)
	w.ToyAt, w.TargetAt, w.Agent = Point{3, 5}, Point{9, 9}, Point{4, 5}
	w.Step(West) // (2,5) has floor all around: allowed
	if w.ToyAt != (Point{2, 5}) {
		t.Fatalf("toy %v, want (2,5)", w.ToyAt)
	}
	before := w.Agent
	if w.Step(West); w.ToyAt != (Point{2, 5}) || w.Agent != before {
		t.Fatalf("the toy was pushed next to the edge: toy %v agent %v", w.ToyAt, w.Agent)
	}
}

func TestEnergyDrainsChargesAndIsCapped(t *testing.T) {
	w := openWorld(t)
	w.Step(Stay)
	if want := w.Cfg.EnergyStart - w.Cfg.EnergyDrain; math.Abs(w.Energy-want) > 1e-9 {
		t.Fatalf("energy %v after one step, want %v", w.Energy, want)
	}
	w.Energy = 40
	w.item[w.idx(Point{6, 5})] = Charger
	w.Step(East)
	if want := 40 - w.Cfg.EnergyDrain + w.Cfg.ChargerGain; math.Abs(w.Energy-want) > 1e-9 {
		t.Fatalf("energy %v on the charger, want %v", w.Energy, want)
	}
	for i := 0; i < 30; i++ {
		w.Step(Stay)
	}
	if w.Energy != w.Cfg.EnergyStart {
		t.Fatalf("energy %v, want the cap %v", w.Energy, w.Cfg.EnergyStart)
	}
	w.Energy = 0.01
	w.Agent = Point{8, 8}
	w.Step(Stay)
	if w.Energy != 0 {
		t.Fatalf("energy %v, want the floor 0", w.Energy)
	}
}

func tvWorld(t *testing.T, tvOn bool) *World {
	w := openWorld(t)
	w.TVOn, w.TVTop = tvOn, Point{10, 10}
	for _, q := range tvCells(w.TVTop) {
		w.base[w.idx(q)] = TV
	}
	w.tvPix = [4]uint8{1, 2, 3, 4}
	return w
}

func TestNoisyTVResamplesOnlyNextToTheAgentAndOnlyWhenOn(t *testing.T) {
	w := tvWorld(t, true)
	w.Agent = Point{5, 5}
	w.Step(Stay)
	if w.tvPix != [4]uint8{1, 2, 3, 4} {
		t.Fatal("the TV changed with the agent far away")
	}
	w.Agent = Point{9, 10}
	changed := 0
	for i := 0; i < 20; i++ {
		before := w.tvPix
		w.Step(Stay)
		if w.tvPix != before {
			changed++
		}
	}
	if changed < 18 {
		t.Fatalf("the TV changed in %d of 20 steps next to the agent", changed)
	}
	off := tvWorld(t, false)
	off.Agent = Point{9, 10}
	for i := 0; i < 20; i++ {
		off.Step(Stay)
	}
	if off.tvPix != [4]uint8{1, 2, 3, 4} {
		t.Fatal("a TV-off screen changed")
	}
	if !w.NearTV(Point{9, 9}) || !w.NearTV(Point{12, 12}) || w.NearTV(Point{8, 10}) || w.NearTV(Point{13, 10}) {
		t.Fatal("NearTV is not Chebyshev distance 1 of the 2x2 block")
	}
}

func TestObservationHashSeesTVPixelsAndSummaryIsText(t *testing.T) {
	w := tvWorld(t, false)
	w.Agent = Point{9, 10}
	h1 := func() uint64 { o := w.Observe(); return o.Hash() }
	a := h1()
	w.tvPix[0] = 9
	if a == h1() {
		t.Fatal("the hash ignores the TV pixels")
	}
	o := w.Observe()
	s := o.Summary()
	if !strings.Contains(s, "@") || !strings.Contains(s, "energy 100") || strings.Count(s, "\n") < ViewSize+1 {
		t.Fatalf("summary:\n%s", s)
	}
}
