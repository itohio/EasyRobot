package main

import (
	"compress/gzip"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// synth builds a summary from a function of (agent, seed, tv) returning the metrics of that life.
func synth(arms []string, seeds int, f func(agent string, seed int, tv string) map[string]float64) *Summary {
	s := &Summary{Hash: "h", Rows: map[key]map[string]float64{}}
	for _, a := range arms {
		for seed := 0; seed < seeds; seed++ {
			for _, tv := range []string{"on", "off"} {
				row := map[string]float64{"steps": 20000, "falls": 0}
				for k, v := range f(a, seed, tv) {
					row[k] = v
				}
				s.Rows[key{a, seed, tv}] = row
			}
		}
	}
	return s
}

// wobble is a small deterministic perturbation of seed i, distinct per i, in (-0.5, 0.5).
func wobble(i int) float64 { return float64((i*7)%11)/11 - 0.45 }

func h1Summary(tShare, b1Share, b6Share, tpeShare, offShare, tCov, b1Cov float64) *Summary {
	return h1SummarySpread(tShare, b1Share, b6Share, tpeShare, offShare, tCov, b1Cov, 1.3)
}

// h1SummarySpread gives every seed of arm number i a drift of 0.001*(seed+1)*(1+spread*i) on top of its share, plus a small mixed-sign
// wobble: with a spread the paired differences between two arms have the same sign and are all different; with none they are noise.
func h1SummarySpread(tShare, b1Share, b6Share, tpeShare, offShare, tCov, b1Cov, spread float64) *Summary {
	arms := []string{"T-multi", "B1", "B6", "T-PE"}
	return synth(arms, 12, func(a string, seed int, tv string) map[string]float64 {
		i := 0
		for j, x := range arms {
			if x == a {
				i = j
			}
		}
		w := 0.001*float64(seed+1)*(1+spread*float64(i)) + 0.0004*wobble(seed*3+i)
		share := map[string]float64{"T-multi": tShare, "B1": b1Share, "B6": b6Share, "T-PE": tpeShare}[a]
		if tv == "off" {
			share = offShare
		}
		cov := 1000.0
		if a == "T-multi" {
			cov = tCov
		}
		if a == "B1" {
			cov = b1Cov
		}
		return map[string]float64{"tv_share": share + w, "coverage": cov + float64(seed)}
	})
}

func TestH1HoldsWhenTLowerThanEveryBaselineWithCoverageAndTheTrapExists(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: h1Summary(0.01, 0.30, 0.25, 0.10, 0.02, 990, 1000), Alias: map[string]string{}}
	h, err := H1(e)
	if err != nil {
		t.Fatal(err)
	}
	if h.Verdict != "H1 HOLDS" {
		t.Fatalf("verdict %q, want H1 HOLDS", h.Verdict)
	}
	if len(h.Comparisons) != 3 || len(h.Seeds) != 12 {
		t.Fatalf("%d comparisons over %d seeds, want 3 over 12", len(h.Comparisons), len(h.Seeds))
	}
	for _, c := range h.Comparisons {
		if !c.Pass() || c.Median >= 0 {
			t.Errorf("%s: pass=%v median=%v", c.Name, c.Pass(), c.Median)
		}
		// exact two-sided p of 12 pairs that all point one way is 2/2^12; Holm over 3 multiplies the smallest by 3, the next by 2, the last by 1.
		if c.Raw != 2.0/4096 {
			t.Errorf("%s: raw p %v, want %v", c.Name, c.Raw, 2.0/4096)
		}
	}
}

// A baseline TV share equal on and off is not trapped: H1 is uninformative whatever T does.
func TestH1IsUninformativeWhenNeitherBaselineIsTrapped(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: h1Summary(0.01, 0.30, 0.25, 0.10, 0.30, 990, 1000), Alias: map[string]string{}}
	// B1 and B6 read 0.30/0.25 with the TV on and 0.30 with it off (the same for every arm off)
	for k, row := range e.Sum.Rows {
		if k.tv == "off" && (k.agent == "B1" || k.agent == "B6") {
			row["tv_share"] = e.Sum.Rows[key{k.agent, k.seed, "on"}]["tv_share"]
		}
	}
	h, err := H1(e)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(h.Verdict, "UNINFORMATIVE") {
		t.Fatalf("verdict %q, want UNINFORMATIVE", h.Verdict)
	}
}

// T lower than B1 and B6 but not than T-PE: the refutation that says LP adds nothing over raw prediction error.
func TestH1FailureAgainstTPEOnlyNamesTheLPDecision(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: h1Summary(0.01, 0.30, 0.25, 0.01, 0.02, 990, 1000), Alias: map[string]string{}}
	for k, row := range e.Sum.Rows { // T-PE is T-multi plus noise of mixed sign
		if k.agent == "T-PE" && k.tv == "on" {
			row["tv_share"] = e.Sum.Rows[key{"T-multi", k.seed, "on"}]["tv_share"] + 0.0004*wobble(k.seed*5+2)
		}
	}
	h, err := H1(e)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(h.Verdict, "H1 REFUTED") || !strings.Contains(h.Verdict, "T-PE") || strings.Contains(h.Verdict, "B1") {
		t.Fatalf("verdict %q, want a refutation naming only T-PE", h.Verdict)
	}
	if !strings.Contains(h.Consequence, "drop LP_s") {
		t.Errorf("consequence %q, want the drop-LP_s rule", h.Consequence)
	}
}

// Coverage of T more than 10% under B1's refutes H1 even when T is lowest at the TV; 10% is the margin on the lower bound of the interval.
func TestH1CoverageInferiorToB1Refutes(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: h1Summary(0.01, 0.30, 0.25, 0.10, 0.02, 800, 1000), Alias: map[string]string{}}
	h, err := H1(e)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(h.Verdict, "coverage is inferior") {
		t.Fatalf("verdict %q, want a coverage refutation", h.Verdict)
	}
	e = &Env{GapFloor: testFloor, Sum: h1Summary(0.01, 0.30, 0.25, 0.10, 0.02, 930, 1000), Alias: map[string]string{}}
	if h, _ = H1(e); h.Verdict != "H1 HOLDS" {
		t.Errorf("coverage 7%% under B1: verdict %q, want H1 HOLDS (inside the margin)", h.Verdict)
	}
}

func TestHypothesisIsNotComputableWithoutItsArms(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: synth([]string{"B1", "B6"}, 10, func(string, int, string) map[string]float64 { return map[string]float64{} }), Alias: map[string]string{}}
	for _, f := range []func(*Env) (*HypReport, error){H1, H2, H3, H4} {
		h, err := f(e)
		if err != nil {
			t.Fatal(err)
		}
		if h.Computable() || !strings.HasPrefix(h.Verdict, "NOT COMPUTABLE") {
			t.Errorf("%s: verdict %q, want NOT COMPUTABLE", h.ID, h.Verdict)
		}
	}
	h, _ := H1(e)
	if got := strings.Join(h.Missing, ","); got != "T-multi,T-PE" {
		t.Errorf("H1 missing %q, want T-multi,T-PE", got)
	}
}

// sSummary makes B0 score 0 and every specialist 1 on each of the four drives, and each other arm score[arm] + a per-seed wobble, so S of an arm is that.
func sSummary(seeds int, score map[string]float64, noise float64) *Summary {
	arms := []string{"B0", "Spec-novelty", "Spec-skill", "Spec-valence", "Spec-energy"}
	for a := range score {
		arms = append(arms, a)
	}
	return synth(arms, seeds, func(a string, seed int, tv string) map[string]float64 {
		base := map[string]float64{"B0": 0, "Spec-novelty": 1, "Spec-skill": 1, "Spec-valence": 1, "Spec-energy": 1}
		v, ok := base[a]
		if !ok {
			v = score[a] + noise*wobble(seed)
		}
		// metrics differ in scale so that a normaliser that is not per drive would show
		return map[string]float64{"m_nov": v * 400, "m_skill": v, "m_val": v * 30, "m_en": v / 2,
			"tv_share": 0}
	})
}

func TestScoreNormalisesEachDriveBetweenB0AndItsSpecialist(t *testing.T) {
	// m_nov: B0 100, specialist 500, arm 300: 0.5; m_skill: B0 0.2, specialist 0.8, arm 0.8: 1; m_val: B0 -5, specialist 15, arm -15: -0.5; m_en: B0 0.5, specialist 1, arm 0.5: 0.
	s := &Summary{Hash: "h", Rows: map[key]map[string]float64{
		{"B0", 1, "on"}:           {"m_nov": 100, "m_skill": 0.2, "m_val": -5, "m_en": 0.5},
		{"Spec-novelty", 1, "on"}: {"m_nov": 500, "m_skill": 0, "m_val": 0, "m_en": 0},
		{"Spec-skill", 1, "on"}:   {"m_nov": 0, "m_skill": 0.8, "m_val": 0, "m_en": 0},
		{"Spec-valence", 1, "on"}: {"m_nov": 0, "m_skill": 0, "m_val": 15, "m_en": 0},
		{"Spec-energy", 1, "on"}:  {"m_nov": 0, "m_skill": 0, "m_val": 0, "m_en": 1},
		{"X", 1, "on"}:            {"m_nov": 300, "m_skill": 0.8, "m_val": -15, "m_en": 0.5},
	}}
	e := &Env{GapFloor: testFloor, Sum: s, Alias: map[string]string{}}
	drv, err := e.driveScores("X", "on", []int{1})
	if err != nil {
		t.Fatal(err)
	}
	for d, want := range []float64{0.5, 1, -0.5, 0} {
		near(t, drives[d].Name, drv[d][0], want, 1e-12)
	}
	near(t, "S", score(drv)[0], 0.25, 1e-12)
}

func h2Scores(b3 float64) map[string]float64 {
	return map[string]float64{"T-multi": 0.8, "B3": b3, "B5": 0.4, "B4": 0.2, "B7": 0.3}
}

func TestH2HoldsWhenTBeatsAllFour(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: sSummary(12, h2Scores(0.5), 0.05), Alias: map[string]string{}}
	h, err := H2(e)
	if err != nil {
		t.Fatal(err)
	}
	if h.Verdict != "H2 HOLDS vs all four" {
		t.Fatalf("verdict %q", h.Verdict)
	}
	for _, c := range h.Comparisons {
		if c.Median <= 0 || !c.Pass() {
			t.Errorf("%s: median %v pass %v", c.Name, c.Median, c.Pass())
		}
	}
}

func TestH2FailureAgainstB3OnlyIsTheDesignerResult(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: sSummary(12, h2Scores(0.8), 0.05), Alias: map[string]string{}}
	// B3 = T-multi + a wobble of the opposite phase so that the paired differences straddle zero
	for k, row := range e.Sum.Rows {
		if k.agent == "B3" {
			for _, m := range []string{"m_nov", "m_skill", "m_val", "m_en"} {
				scale := map[string]float64{"m_nov": 400, "m_skill": 1, "m_val": 30, "m_en": 0.5}[m]
				row[m] = (0.8 + 0.05*wobble(k.seed+3)) * scale
			}
		}
	}
	h, err := H2(e)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(h.Verdict, "vs B3 only") || !strings.Contains(h.Consequence, "ship B3") {
		t.Fatalf("verdict %q consequence %q, want the B3-only rule", h.Verdict, h.Consequence)
	}
}

func TestH3TestedInTVOnAndDescribedInTVOff(t *testing.T) {
	s := sSummary(12, map[string]float64{"T-multi": 0.8, "T-single": 0.5}, 0.05)
	e := &Env{GapFloor: testFloor, Sum: s, Alias: map[string]string{}}
	h, err := H3(e)
	if err != nil {
		t.Fatal(err)
	}
	if h.Verdict != "H3 HOLDS" || len(h.Comparisons) != 2 || !h.Comparisons[1].Descriptive {
		t.Fatalf("verdict %q, %d comparisons (second descriptive: %v), want H3 HOLDS and a descriptive TV-off row", h.Verdict, len(h.Comparisons), len(h.Comparisons) > 1 && h.Comparisons[1].Descriptive)
	}
	// the TV-off row is not part of the Holm family: its p-value does not change the first row's.
	near(t, "holm of the tested row", h.Comparisons[0].Holm, h.Comparisons[0].Raw, 1e-15)
}

// hazard builds the H4 input: hard = base + gap(a), belief = base, per seed; kappa 1 only.
func hazard(seeds int, gap map[float64]float64) *Hazard {
	h := &Hazard{}
	for _, a := range []float64{0.9, 0.75, 0.6, 1.0} {
		for s := 0; s < seeds; s++ {
			base := 0.05 + 0.01*wobble(s)
			h.Rows = append(h.Rows, HazardRow{s, a, 1, "belief", base})
			h.Rows = append(h.Rows, HazardRow{s, a, 1, "hard", base + gap[a] + 0.002*wobble(s+5)})
		}
	}
	return h
}

func TestH4HoldsWhenTheGapIsLargeAtLowAccuracyAndGrowsAsAccuracyFalls(t *testing.T) {
	h, err := H4(&Env{GapFloor: testFloor, Sum: &Summary{}, Haz: hazard(12, map[float64]float64{0.9: 0.01, 0.75: 0.05, 0.6: 0.12, 1.0: 0}), Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	if h.Verdict != "H4 HOLDS" || len(h.Comparisons) != 3 {
		t.Fatalf("verdict %q with %d comparisons, want H4 HOLDS with 3", h.Verdict, len(h.Comparisons))
	}
	if h.Comparisons[2].Page == nil || h.Comparisons[2].Page.Blocks != 12 {
		t.Errorf("third comparison is not Page's L over 12 blocks: %+v", h.Comparisons[2])
	}
}

func TestH4LevelsPassTrendFailsWhenTheGapIsLargeButFlat(t *testing.T) {
	h, err := H4(&Env{GapFloor: testFloor, Sum: &Summary{}, Haz: hazard(12, map[float64]float64{0.9: 0.10, 0.75: 0.10, 0.6: 0.10, 1.0: 0}), Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	if h.Verdict != "H4 LEVELS PASS, TREND FAILS" {
		t.Fatalf("verdict %q, want the levels-pass-trend-fails rule", h.Verdict)
	}
}

func TestH4RefutedWhenBeliefIsNotBetterAtBothLowLevels(t *testing.T) {
	// a pass at a = 0.6 alone is not support: the gap is zero at 0.75
	h, err := H4(&Env{GapFloor: testFloor, Sum: &Summary{}, Haz: hazard(12, map[float64]float64{0.9: 0, 0.75: 0, 0.6: 0.12, 1.0: 0}), Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(h.Verdict, "H4 REFUTED") {
		t.Fatalf("verdict %q, want H4 REFUTED on the levels", h.Verdict)
	}
	if h.Comparisons[0].Pass() || !h.Comparisons[1].Pass() {
		t.Errorf("a=0.75 pass=%v a=0.6 pass=%v, want the setup: only a=0.6 passes", h.Comparisons[0].Pass(), h.Comparisons[1].Pass())
	}
}

func TestH4NeedsEveryAccuracyOfTheTrend(t *testing.T) {
	hz := hazard(12, map[float64]float64{0.9: 0.01, 0.75: 0.05, 0.6: 0.12})
	var rows []HazardRow
	for _, r := range hz.Rows {
		if r.A != 0.75 {
			rows = append(rows, r)
		}
	}
	hz.Rows = rows
	h, err := H4(&Env{GapFloor: testFloor, Sum: &Summary{}, Haz: hz, Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	if h.Computable() || !strings.Contains(h.Verdict, "a=0.75") {
		t.Errorf("verdict %q, want NOT COMPUTABLE naming a=0.75", h.Verdict)
	}
}

// Holm across the 11 primary tests: a result that passes within its hypothesis and fails across them is flagged.
func TestSensitivityFlagsAResultThatPassesOnlyWithinItsHypothesis(t *testing.T) {
	scores := map[string]float64{"T-multi": 0.8, "T-single": 0.4, "B3": 0.8, "B5": 0.8, "B4": 0.8, "B7": 0.8}
	e := &Env{GapFloor: testFloor, Sum: sSummary(8, scores, 0.3), Alias: map[string]string{}}
	// H3: every one of 8 seeds favours T-multi: p = 2/256 = 0.0078, passes within H3 (one test) and is 11 * 0.0078 = 0.086 across 11.
	for k, row := range e.Sum.Rows {
		if k.agent == "T-multi" {
			for _, m := range []string{"m_nov", "m_skill", "m_val", "m_en"} {
				scale := map[string]float64{"m_nov": 400, "m_skill": 1, "m_val": 30, "m_en": 0.5}[m]
				row[m] = (0.8 + 0.01*wobble(k.seed)) * scale
			}
		}
		if k.agent != "T-multi" && k.agent != "T-single" && k.agent != "B0" && !strings.HasPrefix(k.agent, "Spec") {
			// B3, B5, B4, B7: indistinguishable from T-multi, p large
			for _, m := range []string{"m_nov", "m_skill", "m_val", "m_en"} {
				scale := map[string]float64{"m_nov": 400, "m_skill": 1, "m_val": 30, "m_en": 0.5}[m]
				row[m] = (0.8 + 0.01*wobble(k.seed+4*len(k.agent))) * scale
			}
		}
	}
	hs := []*HypReport{}
	h2, err := H2(e)
	if err != nil {
		t.Fatal(err)
	}
	h3, err := H3(e)
	if err != nil {
		t.Fatal(err)
	}
	h1, err := H1(&Env{GapFloor: testFloor, Sum: h1SummarySpread(0.10, 0.10, 0.10, 0.10, 0.02, 990, 1000, 0), Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	h4, err := H4(&Env{GapFloor: testFloor, Sum: &Summary{}, Haz: hazard(8, map[float64]float64{0.9: 0, 0.75: 0, 0.6: 0}), Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	hs = append(hs, h1, h2, h3, h4)
	if !h3.Comparisons[0].Pass() {
		t.Fatalf("setup: H3 does not pass within itself (p=%v holm=%v)", h3.Comparisons[0].Raw, h3.Comparisons[0].Holm)
	}
	notes := strings.Join(Sensitivity(hs), "\n")
	if !strings.Contains(notes, "FLAG: T-multi vs T-single") {
		t.Errorf("sensitivity notes do not flag H3:\n%s", notes)
	}
	for _, h := range hs {
		for _, c := range h.Comparisons {
			if !c.Descriptive && c.HolmAll < c.Holm-1e-15 {
				t.Errorf("%s: the across-all Holm p %v is under the within-hypothesis one %v", c.Name, c.HolmAll, c.Holm)
			}
		}
	}
}

func TestSensitivityIsNotComputedWithAMissingHypothesis(t *testing.T) {
	h, _ := H4(&Env{GapFloor: testFloor, Sum: &Summary{}, Alias: map[string]string{}})
	if n := strings.Join(Sensitivity([]*HypReport{h}), " "); !strings.Contains(n, "NOT COMPUTABLE") {
		t.Errorf("notes %q, want NOT COMPUTABLE", n)
	}
}

func TestStandInReportsAreMarkedAsNotAResult(t *testing.T) {
	e := &Env{GapFloor: testFloor, Sum: h1Summary(0.01, 0.30, 0.25, 0.10, 0.02, 990, 1000), Alias: map[string]string{}}
	r := &Run{PreregSHA: "abc", Summary: "s.csv", Alias: map[string]string{"T-multi": "B1"}}
	h, _ := H1(e)
	md := r.Markdown(h)
	if !strings.HasPrefix(md, "> **NOT A PRE-REGISTERED RESULT: STAND-IN RUN.**") || !strings.Contains(md, "T-multi read from agent B1") || !strings.Contains(md, "prereg_sha256: abc") {
		t.Errorf("report lacks the stand-in banner as its first line, or the hash:\n%s", md)
	}
	if first := strings.SplitN(md, "\n", 2)[0]; !strings.Contains(first, "Development data (seeds 0-9), not a confirmatory result.") {
		t.Errorf("first line %q does not say it is development data", first)
	}
	r.Alias = nil
	md = r.Markdown(h)
	if strings.Contains(md, "STAND-IN") {
		t.Error("a report without aliases carries the stand-in banner")
	}
	if first := strings.SplitN(md, "\n", 2)[0]; first != "> **Development data (seeds 0-9), not a confirmatory result.**" {
		t.Errorf("first line of a development report is %q", first)
	}
	r.Confirmatory = true
	if first := strings.SplitN(r.Markdown(h), "\n", 2)[0]; first != "> **Confirmatory seeds.**" {
		t.Errorf("first line of a confirmatory report is %q", first)
	}
}

func TestAliasReadsTheOtherAgentsRows(t *testing.T) {
	s := h1Summary(0.01, 0.30, 0.25, 0.10, 0.02, 990, 1000)
	e := &Env{GapFloor: testFloor, Sum: s, Alias: map[string]string{"T-multi": "B6"}}
	got := e.metric("T-multi", "on", "tv_share", []int{3})[0]
	want := s.Rows[key{"B6", 3, "on"}]["tv_share"]
	if got != want {
		t.Errorf("T-multi read %v, want B6's %v", got, want)
	}
}

func writeFile(t *testing.T, dir, name, text string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(text), 0o644); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestReadSummaryParsesStepOnesFormat(t *testing.T) {
	dir := t.TempDir()
	p := writeFile(t, dir, "summary.csv", "# prereg_sha256=abc123\nagent,seed,tv,steps,coverage,tv_share,m_nov,m_skill,m_val,m_en,cov_gain_q4,hazard_miss,hazard_steps,falls,reflex_stops,bumps,toy_solved\nB1,3,on,20000,812,0.250000,120.0,0.5000,12.5000,0.9000,2.0,-1.000000,0,0,4,7,2\nB1,3,off,20000,900,0.020000,100.0,0.4000,10.0000,0.8000,0.0,0.250000,310,0,3,6,1\n")
	s, err := ReadSummary(p)
	if err != nil {
		t.Fatal(err)
	}
	if s.Hash != "abc123" || len(s.Rows) != 2 {
		t.Fatalf("hash %q, %d rows", s.Hash, len(s.Rows))
	}
	near(t, "tv_share", s.Rows[key{"B1", 3, "on"}]["tv_share"], 0.25, 1e-12)
	near(t, "coverage off", s.Rows[key{"B1", 3, "off"}]["coverage"], 900, 1e-12)
	near(t, "column added after step 1, read by name", s.Rows[key{"B1", 3, "off"}]["hazard_miss"], 0.25, 1e-12)
	near(t, "falls is not shifted by the inserted columns", s.Rows[key{"B1", 3, "on"}]["bumps"], 7, 1e-12)
	if got := s.Seeds(); len(got) != 1 || got[0] != 3 {
		t.Errorf("seeds %v, want [3]", got)
	}
}

func TestReadSummaryRefusesWhatItCannotTrust(t *testing.T) {
	dir := t.TempDir()
	cases := map[string]string{
		"no hash line":   "agent,seed,tv\nB1,3,on\n",
		"missing column": "# prereg_sha256=a\nagent,seed,tv,steps\nB1,3,on,1\n",
		"duplicate row":  "# prereg_sha256=a\nagent,seed,tv,steps,coverage,tv_share,m_nov,m_skill,m_val,m_en,falls,reflex_stops,bumps,toy_solved\nB1,3,on,1,1,1,1,1,1,1,0,0,0,0\nB1,3,on,1,1,1,1,1,1,1,0,0,0,0\n",
		"bad number":     "# prereg_sha256=a\nagent,seed,tv,steps,coverage,tv_share,m_nov,m_skill,m_val,m_en,falls,reflex_stops,bumps,toy_solved\nB1,3,on,1,x,1,1,1,1,1,0,0,0,0\n",
	}
	for name, text := range cases {
		if _, err := ReadSummary(writeFile(t, dir, strings.ReplaceAll(name, " ", "_")+".csv", text)); err == nil {
			t.Errorf("%s: want an error", name)
		}
	}
}

func TestPreregHashAndSeedGuard(t *testing.T) {
	dir := t.TempDir()
	cfg := writeFile(t, dir, "configs.json", `{"seeds":{"development":[0,1,2],"confirmatory":[1000,1001]},"metrics":{"gapFloor":{"nov":20,"skill":0.1,"val":5,"en":0.05}}}`)
	md := writeFile(t, dir, "PREREGISTRATION.md", "prereg text\n")
	p, err := LoadPrereg(cfg, md)
	if err != nil {
		t.Fatal(err)
	}
	// sha256 of "prereg text\n" followed by the configs bytes, computed offline with hashlib: the order of step 1's PreregSHA (markdown, then configs).
	if want := "5801c8258362c25954e03913e9c23280ab95a3e989ed0af27bfe0dfb80781193"; p.Hash != want {
		t.Errorf("hash %s, want %s", p.Hash, want)
	}
	if p.GapFloor["nov"] != 20 || p.GapFloor["en"] != 0.05 {
		t.Errorf("gap floors %v, want the ones of metrics.gapFloor", p.GapFloor)
	}
	if _, err := LoadPrereg(writeFile(t, dir, "nofloor.json", `{"seeds":{}}`), md); err == nil {
		t.Error("configs without gap floors: want an error")
	}
	if err := p.CheckSeeds([]int{0, 2}, false); err != nil {
		t.Errorf("development seeds refused: %v", err)
	}
	if err := p.CheckSeeds([]int{0, 1000}, false); err == nil || !strings.Contains(err.Error(), "seed 1000") {
		t.Errorf("a confirmatory seed in a development run: %v, want a refusal naming seed 1000", err)
	}
	if err := p.CheckSeeds([]int{1000, 1001}, true); err != nil {
		t.Errorf("confirmatory seeds refused with -confirmatory: %v", err)
	}
	if err := p.CheckSeeds([]int{1000, 1}, true); err == nil {
		t.Error("a development seed in a confirmatory run: want a refusal")
	}
}

func TestLedgerGuardCountsFocusChanges(t *testing.T) {
	dir := t.TempDir()
	// the companion file of the focus decisions sits next to the ledger and is not one
	if err := os.WriteFile(filepath.Join(dir, "T-multi-seed1-tvon.focus.csv.gz"), []byte("not gzip"), 0o644); err != nil {
		t.Fatal(err)
	}
	f, err := os.Create(filepath.Join(dir, "T-multi-seed1-tvon.csv.gz"))
	if err != nil {
		t.Fatal(err)
	}
	zw := gzip.NewWriter(f)
	fmt.Fprint(zw, "# prereg_sha256=abc agent=T-multi seed=1 tv=on\nstep,x,y,action,state,focus,reason,reward,energy,probe,toy_solved,refused,near_tv\n")
	focus := []string{"nov", "nov", "val", "val", "val", "nov", "nov", "nov", "nov", "nov"} // 2 changes in 10 steps
	reason := []string{"0", "0", "4", "0", "0", "", "0", "0", "0", "0"}                     // the switch at step 5 has none
	for i, fo := range focus {
		fmt.Fprintf(zw, "%d,0,0,0,s,%s,%s,0,100.00,-1,false,false,false\n", i, fo, reason[i])
	}
	zw.Close()
	f.Close()
	got, err := ReadLedgerGuards(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].Steps != 10 || got[0].FocusSwitches != 2 {
		t.Fatalf("%+v, want 1 ledger of 10 steps with 2 switches", got)
	}
	near(t, "per 1000", got[0].SwitchesPer1000, 200, 1e-9)
	if !got[0].HasReason || got[0].NoReason != 1 {
		t.Errorf("%+v, want 1 of the 2 switches without a reason", got[0])
	}
}

var testFloor = map[string]float64{"nov": 20, "skill": 0.1, "val": 5, "en": 0.05}

// The gap Spec-d minus B0 is floored before S divides by it (amendment 1): a specialist level with B0, or under it, does not make S undefined or flip its sign.
func TestGapFloorReplacesAZeroOrNegativeGap(t *testing.T) {
	s := sSummary(4, map[string]float64{"T-multi": 0.5}, 0)
	for k, row := range s.Rows {
		switch {
		case k.agent == "Spec-novelty" && k.seed == 1:
			row["m_nov"] = s.Rows[key{"B0", k.seed, k.tv}]["m_nov"] // gap 0
		case k.agent == "Spec-novelty" && k.seed == 2:
			row["m_nov"] = s.Rows[key{"B0", k.seed, k.tv}]["m_nov"] - 50 // gap -50
		}
	}
	e := &Env{GapFloor: testFloor, Sum: s, Alias: map[string]string{}}
	drv, err := e.driveScores("T-multi", "on", []int{0, 1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	// T-multi's m_nov is 200 and B0's 0: the gap is 400 on seeds 0 and 3 and floored to 20 on seeds 1 and 2.
	for i, want := range []float64{0.5, 10, 10, 0.5} {
		near(t, "novelty score", drv[0][i], want, 1e-12)
	}
	e.GapFloor = nil
	if _, err := e.driveScores("T-multi", "on", []int{1}); err == nil {
		t.Error("no error for a gap of 0 without a floor")
	}
}

// Six seeds all pointing one way give an exact two-sided p of 2/64 = 0.031 for each of the three H1 comparisons: significant alone, but Holm over 3
// multiplies the smallest by 3 (0.094), so none passes and H1 is not supported.
func TestHolmWithinTheHypothesisCanTurnARawSignificantResultIntoANonResult(t *testing.T) {
	s := h1Summary(0.01, 0.30, 0.25, 0.10, 0.02, 990, 1000)
	for k := range s.Rows {
		if k.seed >= 6 {
			delete(s.Rows, k)
		}
	}
	h, err := H1(&Env{GapFloor: testFloor, Sum: s, Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range h.Comparisons {
		near(t, c.Name+" raw", c.Raw, 2.0/64, 1e-15)
		near(t, c.Name+" holm", c.Holm, 3*2.0/64, 1e-15)
		if c.Pass() {
			t.Errorf("%s passes with raw p %v: the correction was not applied", c.Name, c.Raw)
		}
	}
	if !strings.HasPrefix(h.Verdict, "H1 REFUTED") {
		t.Errorf("verdict %q, want H1 REFUTED", h.Verdict)
	}
}

// The non-inferiority check is on the lower bound of the interval, not on the point estimate: T's coverage is 5% under B1's on average here,
// inside the margin, but it varies so much between seeds that the lower bound is far under -10%.
func TestH1CoverageUsesTheLowerBoundNotThePointEstimate(t *testing.T) {
	s := h1Summary(0.01, 0.30, 0.25, 0.10, 0.02, 990, 1000)
	for k, row := range s.Rows {
		if k.agent == "T-multi" && k.tv == "on" {
			row["coverage"] = 950 + 600*wobble(k.seed)
		}
	}
	h, err := H1(&Env{GapFloor: testFloor, Sum: s, Alias: map[string]string{}})
	if err != nil {
		t.Fatal(err)
	}
	var line string
	for _, l := range h.Lines {
		if strings.HasPrefix(l, "Coverage non-inferiority") {
			line = l
		}
	}
	if !strings.Contains(line, "NOT non-inferior") || !strings.Contains(h.Verdict, "coverage is inferior") {
		t.Errorf("verdict %q, line %q: want a coverage refutation", h.Verdict, line)
	}
	if !strings.Contains(line, "= -0.0") {
		t.Errorf("line %q: the point estimate should be a few percent under B1, inside the margin", line)
	}
}

func TestHazardIsReadFromTheH4AgentsOfTheSummary(t *testing.T) {
	s := &Summary{Rows: map[key]map[string]float64{
		{"H4-belief-a0.75-k1", 4, "off"}: {"hazard_miss": 0.10},
		{"H4-hard-a0.75-k1", 4, "off"}:   {"hazard_miss": 0.20},
		{"H4-hard-a1-k0.5", 4, "off"}:    {"hazard_miss": 0.01},
		{"T-multi", 4, "on"}:             {"hazard_miss": -1},
	}}
	h, err := HazardFromSummary(s)
	if err != nil {
		t.Fatal(err)
	}
	want := []HazardRow{{4, 0.75, 1, "belief", 0.10}, {4, 0.75, 1, "hard", 0.20}, {4, 1, 0.5, "hard", 0.01}}
	if len(h.Rows) != 3 || h.Rows[0] != want[0] || h.Rows[1] != want[1] || h.Rows[2] != want[2] {
		t.Errorf("rows %+v, want %+v", h.Rows, want)
	}
	if h, err := HazardFromSummary(&Summary{Rows: map[key]map[string]float64{{"B0", 0, "on"}: {}}}); h != nil || err != nil {
		t.Errorf("no H4 agents: %v, %v, want nil and no error", h, err)
	}
	s.Rows[key{"H4-hard-a0.6-k1", 4, "off"}] = map[string]float64{"hazard_miss": -1}
	if _, err := HazardFromSummary(s); err == nil || !strings.Contains(err.Error(), "no judge") {
		t.Errorf("a life with no judge: %v, want an error", err)
	}
}

func TestReasonGuardNamesTheLedgersWithASwitchWithoutAReason(t *testing.T) {
	ls := []LedgerGuard{
		{Name: "T-multi-seed0-tvon", FocusSwitches: 30, HasReason: true},
		{Name: "T-PE-seed0-tvon", FocusSwitches: 10, HasReason: true, NoReason: 2},
		{Name: "B3-seed0-tvon", FocusSwitches: 5, HasReason: true, NoReason: 5}, // a schedule, not the arbiter
	}
	got := strings.Join(reasonGuard(ls, "d"), "\n")
	if !strings.Contains(got, "2 of 40 switches without a reason over 2 ledgers: VIOLATED") || !strings.Contains(got, "T-PE-seed0-tvon (2)") || strings.Contains(got, "B3") {
		t.Errorf("guard %q", got)
	}
	ls[1].NoReason = 0
	if got := strings.Join(reasonGuard(ls, "d"), ""); !strings.Contains(got, "0 of 40 switches without a reason over 2 ledgers: OK") {
		t.Errorf("guard %q", got)
	}
}
