package main

import (
	"fmt"
	"sort"
	"strings"
)

// alpha is the family-wise level of every Holm family (design 5.4).
const alpha = 0.05

// coverageMargin is the H1 non-inferiority margin: T's coverage must not be under B1's by 10% or more.
const coverageMargin = -0.10

// drives are the four drive metrics of the multi-drive score S, each with the specialist that fixes the focus on it.
var drives = []struct{ Name, Metric, Specialist string }{
	{"novelty", "m_nov", "Spec-nov"},
	{"skill", "m_skill", "Spec-skill"},
	{"valence", "m_val", "Spec-val"},
	{"energy", "m_en", "Spec-en"},
}

// Env is the data of one run of the program.
type Env struct {
	Sum   *Summary
	Haz   *Hazard           // nil when there is no h4.csv
	Alias map[string]string // pre-registered arm name -> the agent whose rows stand in for it (a pipeline check only)

	// ExcludeUndefined drops the seeds on which a drive's normaliser (Spec-d minus B0) is zero from S, and says so in the report
	// as a deviation. Without it such a seed is an error: S is undefined there, and silently dropping seeds is not allowed.
	ExcludeUndefined bool
}

// agent returns the agent whose rows an arm name reads.
func (e *Env) agent(arm string) string {
	if a, ok := e.Alias[arm]; ok {
		return a
	}
	return arm
}

// has reports whether the summary has rows of the arm in the TV condition.
func (e *Env) has(arm, tv string) bool {
	a := e.agent(arm)
	for k := range e.Sum.Rows {
		if k.agent == a && k.tv == tv {
			return true
		}
	}
	return false
}

// missing returns the arms with no rows in the condition.
func (e *Env) missing(tv string, arms ...string) []string {
	var out []string
	for _, a := range arms {
		if !e.has(a, tv) {
			out = append(out, a)
		}
	}
	return out
}

// seedsOf returns the seeds for which every arm has a row in the condition, sorted.
func (e *Env) seedsOf(tv string, arms ...string) []int {
	count := map[int]int{}
	for _, arm := range arms {
		a := e.agent(arm)
		for k := range e.Sum.Rows {
			if k.agent == a && k.tv == tv {
				count[k.seed]++
			}
		}
	}
	set := map[int]bool{}
	for s, c := range count {
		if c == len(arms) {
			set[s] = true
		}
	}
	return sortedInts(set)
}

// metric returns the arm's metric over the seeds, in the seeds' order.
func (e *Env) metric(arm, tv, name string, seeds []int) []float64 {
	out := make([]float64, len(seeds))
	for i, s := range seeds {
		out[i] = e.Sum.Rows[key{e.agent(arm), s, tv}][name]
	}
	return out
}

// driveScores returns, per drive, the arm's normalised drive metric over the seeds:
// (m_d(arm) - m_d(B0)) / (m_d(Spec-d) - m_d(B0)), with B0 and the specialist of the same seed. Values below 0 or above 1 are kept.
func (e *Env) driveScores(arm, tv string, seeds []int) ([][]float64, error) {
	out := make([][]float64, len(drives))
	for d, dr := range drives {
		x := e.metric(arm, tv, dr.Metric, seeds)
		b0 := e.metric("B0", tv, dr.Metric, seeds)
		sp := e.metric(dr.Specialist, tv, dr.Metric, seeds)
		out[d] = make([]float64, len(seeds))
		for i := range seeds {
			den := sp[i] - b0[i]
			if den > -1e-9 && den < 1e-9 {
				return nil, fmt.Errorf("seed %d, drive %s: %s and B0 have the same %s (%g): the normaliser is zero, so S is undefined", seeds[i], dr.Name, dr.Specialist, dr.Metric, b0[i])
			}
			out[d][i] = (x[i] - b0[i]) / den
		}
	}
	return out, nil
}

// usable returns the seeds on which every drive has a non-zero normaliser (Spec-d minus B0), and a report line when some do not.
func (e *Env) usable(tv string, seeds []int) ([]int, []string, error) {
	var ok []int
	var bad []string
	for _, seed := range seeds {
		var why []string
		for _, dr := range drives {
			d := e.metric(dr.Specialist, tv, dr.Metric, []int{seed})[0] - e.metric("B0", tv, dr.Metric, []int{seed})[0]
			if d > -1e-9 && d < 1e-9 {
				why = append(why, dr.Name)
			}
		}
		if len(why) == 0 {
			ok = append(ok, seed)
		} else {
			bad = append(bad, fmt.Sprintf("seed %d (%s)", seed, strings.Join(why, ", ")))
		}
	}
	if len(bad) == 0 {
		return ok, nil, nil
	}
	if !e.ExcludeUndefined {
		return nil, nil, fmt.Errorf("S is undefined where a specialist and B0 have the same drive metric (normaliser zero): %s; run with -exclude-undefined-normaliser to drop those seeds and report the deviation", strings.Join(bad, "; "))
	}
	return ok, []string{fmt.Sprintf("DEVIATION: %d of %d seeds excluded because a drive normaliser is zero (S undefined): %s.", len(bad), len(seeds), strings.Join(bad, "; "))}, nil
}

// score is S per seed: the mean over the drives of the normalised drive metrics.
func score(drv [][]float64) []float64 {
	out := make([]float64, len(drv[0]))
	for i := range out {
		for d := range drv {
			out[i] += drv[d][i]
		}
		out[i] /= float64(len(drv))
	}
	return out
}

// Comparison is one pre-registered test of the treatment against a comparator, with its effect size.
type Comparison struct {
	Name        string // "T-multi vs B1"
	Metric      string
	Alt         Alternative
	W           WilcoxonResult
	Raw         float64
	Holm        float64 // within the hypothesis
	HolmAll     float64 // across the 11 primary tests; NaN when not computed
	Median      float64 // median paired difference (first minus second arm)
	CI          CI
	Wanted      string // the direction the hypothesis claims, for the report
	Direction   bool   // the median difference is in the claimed direction
	Descriptive bool   // reported, not tested: no p-value is part of a family
	IQM         []ArmIQM
	Page        *PageResult // set for Page's L test, which has no paired difference
}

// ArmIQM is the interquartile mean of an arm with its stratified bootstrap interval.
type ArmIQM struct {
	Arm string
	IQM float64
	CI  CI
}

// Pass is true when the test is significant after the Holm correction within its hypothesis and the effect has the claimed direction.
func (c Comparison) Pass() bool { return !c.Descriptive && c.Holm < alpha && c.Direction }

// PassAll is Pass with the Holm correction across all primary tests.
func (c Comparison) PassAll() bool { return !c.Descriptive && c.HolmAll < alpha && c.Direction }

// HypReport is the outcome of one hypothesis.
type HypReport struct {
	ID, Title   string
	Endpoint    string
	Missing     []string // inputs that are not in the data: the hypothesis is not computable
	Comparisons []Comparison
	Lines       []string // other results, in order
	Verdict     string
	Consequence string
	Seeds       []int
}

// Computable reports whether the primary tests were run.
func (h *HypReport) Computable() bool { return len(h.Missing) == 0 }

// finish applies the Holm correction within the hypothesis to the non-descriptive comparisons.
func (h *HypReport) finish() {
	var idx []int
	var p []float64
	for i, c := range h.Comparisons {
		if !c.Descriptive {
			idx = append(idx, i)
			p = append(p, c.Raw)
		}
	}
	for j, a := range Holm(p) {
		h.Comparisons[idx[j]].Holm = a
	}
}

// compare is the paired Wilcoxon test of x against y with the median difference and its interval.
func compare(name, metric string, x, y []float64, alt Alternative, wanted string, wantPositive bool) (Comparison, error) {
	w, err := Wilcoxon(x, y, alt)
	if err != nil {
		return Comparison{}, fmt.Errorf("%s: %w", name, err)
	}
	med, ci := MedianDiffCI(name+" "+metric, x, y)
	return Comparison{Name: name, Metric: metric, Alt: alt, W: w, Raw: w.P, HolmAll: nan(), Median: med, CI: ci, Wanted: wanted,
		Direction: (med > 0) == wantPositive && med != 0}, nil
}

func armsList(a ...string) []string { return a }

func notComputable(h *HypReport, tv string, missing []string) bool {
	if len(missing) == 0 {
		return false
	}
	h.Missing = missing
	h.Verdict = "NOT COMPUTABLE: no rows in the summary for " + strings.Join(missing, ", ") + " (TV-" + tv + ")"
	return true
}

// H1: learning-progress boredom spends less time at the noisy TV than the baselines without losing coverage.
func H1(e *Env) (*HypReport, error) {
	h := &HypReport{ID: "H1", Title: "learning-progress boredom spends less time at the noisy TV", Endpoint: "tv_share in TV-on; coverage non-inferior to B1"}
	arms := armsList("T-multi", "B1", "B6", "T-PE")
	if notComputable(h, "on", e.missing("on", arms...)) {
		return h, nil
	}
	h.Seeds = e.seedsOf("on", arms...)
	if len(h.Seeds) < 2 {
		return nil, fmt.Errorf("H1: fewer than 2 seeds have all of %s", strings.Join(arms, ", "))
	}
	t := e.metric("T-multi", "on", "tv_share", h.Seeds)
	for _, comp := range []string{"B1", "B6", "T-PE"} {
		c, err := compare("T-multi vs "+comp, "tv_share (TV-on)", t, e.metric(comp, "on", "tv_share", h.Seeds), TwoSided, "T lower", false)
		if err != nil {
			return nil, err
		}
		c.IQM = []ArmIQM{iqmOf("T-multi", t), iqmOf(comp, e.metric(comp, "on", "tv_share", h.Seeds))}
		h.Comparisons = append(h.Comparisons, c)
	}
	h.finish()

	cov, covCI := RelativeDiffCI("H1 coverage T-multi vs B1", e.metric("T-multi", "on", "coverage", h.Seeds), e.metric("B1", "on", "coverage", h.Seeds))
	covOK := covCI.Lo > coverageMargin
	h.Lines = append(h.Lines, fmt.Sprintf("Coverage non-inferiority (TV-on): (mean T-multi - mean B1) / mean B1 = %+.4f, 95%% bootstrap CI [%+.4f, %+.4f]; non-inferior if the lower bound is above %.2f: %s.", cov, covCI.Lo, covCI.Hi, coverageMargin, yesNo(covOK, "non-inferior", "NOT non-inferior")))

	trapped := 0
	for _, b := range []string{"B1", "B6"} {
		line, ok, err := e.trapCheck(b, h.Seeds)
		if err != nil {
			return nil, err
		}
		if ok {
			trapped++
		}
		h.Lines = append(h.Lines, line)
	}

	var failed []string
	for _, c := range h.Comparisons {
		if !c.Pass() {
			failed = append(failed, strings.TrimPrefix(c.Name, "T-multi vs "))
		}
	}
	switch {
	case trapped == 0:
		h.Verdict = "UNINFORMATIVE: neither B1 nor B6 is trapped by the TV, so H1 is reported as uninformative, not as passed"
		h.Consequence = "the trap must exist for H1 to be informative (design 5.4)"
	case len(failed) == 0 && covOK:
		h.Verdict = "H1 HOLDS"
		h.Consequence = "keep LP_s in the novelty drive as the \"until no longer novel\" rule"
	case !covOK && len(failed) == 0:
		h.Verdict = "H1 REFUTED: T's coverage is inferior to B1's by more than the margin"
		h.Consequence = "redesign the novelty drive before E2 (a coverage loss is a refutation, design 2)"
	default:
		h.Verdict = "H1 REFUTED: T is not significantly lower than " + strings.Join(failed, ", ")
		if len(failed) == 1 && failed[0] == "T-PE" {
			h.Consequence = "LP adds nothing over raw prediction error at the state level: drop LP_s; use state counts with recovery; report it"
		} else {
			h.Consequence = "the arbiter's novelty is no less trap-prone than a plain baseline: redesign the novelty drive before E2"
		}
		if !covOK {
			h.Verdict += "; and T's coverage is inferior to B1's by more than the margin"
			h.Consequence += "; and the coverage loss: redesign the novelty drive before E2"
		}
	}
	return h, nil
}

// trapCheck is the manipulation check: the baseline's TV share with the TV on against TV off, paired by seed, one-sided.
func (e *Env) trapCheck(arm string, seeds []int) (string, bool, error) {
	if !e.has(arm, "off") {
		return fmt.Sprintf("Manipulation check %s: NOT COMPUTABLE: no TV-off rows.", arm), false, nil
	}
	off := e.seedsOf("off", arm)
	common := intersect(seeds, off)
	if len(common) < 2 {
		return fmt.Sprintf("Manipulation check %s: NOT COMPUTABLE: fewer than 2 seeds in both conditions.", arm), false, nil
	}
	on := e.metric(arm, "on", "tv_share", common)
	of := e.metric(arm, "off", "tv_share", common)
	w, err := Wilcoxon(on, of, Greater)
	if err != nil {
		return fmt.Sprintf("Manipulation check %s: no test (%v); the TV share is the same on and off for every seed: not trapped.", arm, err), false, nil
	}
	med, ci := MedianDiffCI("H1 trap "+arm, on, of)
	trapped := w.P < alpha && med > 0
	return fmt.Sprintf("Manipulation check %s (TV-on minus TV-off tv_share, one-sided Wilcoxon, level %.2f, not corrected): n=%d, W+=%g, p=%s, median %+.4f [%+.4f, %+.4f]: %s.", arm, alpha, w.N, w.WPlus, fmtP(w.P), med, ci.Lo, ci.Hi, yesNo(trapped, "trapped", "not trapped")), trapped, nil
}

// H2: the focus arbiter that weighs heterogeneous evidence scores higher than the four alternatives.
func H2(e *Env) (*HypReport, error) {
	h := &HypReport{ID: "H2", Title: "the arbiter scores higher than the designer schedule, the LP bandit, random focus and fixed equal weights", Endpoint: "S in TV-on"}
	comps := []string{"B3", "B5", "B4", "B7"}
	arms := append(armsList("T-multi", "B0"), comps...)
	for _, d := range drives {
		arms = append(arms, d.Specialist)
	}
	if notComputable(h, "on", e.missing("on", arms...)) {
		return h, nil
	}
	var err error
	var notes []string
	if h.Seeds, notes, err = e.usable("on", e.seedsOf("on", arms...)); err != nil {
		return nil, fmt.Errorf("H2: %w", err)
	}
	h.Lines = append(h.Lines, notes...)
	if len(h.Seeds) < 2 {
		return nil, fmt.Errorf("H2: fewer than 2 seeds have every arm and a usable normaliser")
	}
	scored := map[string][][]float64{}
	for _, a := range append(armsList("T-multi"), comps...) {
		drv, err := e.driveScores(a, "on", h.Seeds)
		if err != nil {
			return nil, fmt.Errorf("H2: %w", err)
		}
		scored[a] = drv
	}
	t := score(scored["T-multi"])
	for _, comp := range comps {
		c, err := compare("T-multi vs "+comp, "S (TV-on)", t, score(scored[comp]), TwoSided, "T higher", true)
		if err != nil {
			return nil, err
		}
		c.IQM = []ArmIQM{iqmStrata("T-multi", scored["T-multi"]), iqmStrata(comp, scored[comp])}
		h.Comparisons = append(h.Comparisons, c)
	}
	h.finish()
	var failed []string
	for _, c := range h.Comparisons {
		if !c.Pass() {
			failed = append(failed, strings.TrimPrefix(c.Name, "T-multi vs "))
		}
	}
	sort.Strings(failed)
	switch {
	case len(failed) == 0:
		h.Verdict = "H2 HOLDS vs all four"
		h.Consequence = "build C8 as designed; E2 tests OpenJev as the chooser"
	case strings.Join(failed, ",") == "B3":
		h.Verdict = "H2 REFUTED vs B3 only: T-multi does not beat the fixed designer schedule"
		h.Consequence = "repeats IMGEP and MAGELLAN: ship B3 as the default; keep the arbiter as an option for open-ended worlds; report it"
	default:
		h.Verdict = "H2 REFUTED: T-multi does not beat " + strings.Join(failed, ", ")
		if contains(failed, "B3") {
			h.Consequence = "T-multi is no better than a designer (B3), and adds nothing over " + strings.Join(without(failed, "B3"), ", ") + ": ship B3 as the default and simplify C8 to the winner; report it"
		} else {
			h.Consequence = "heterogeneous evidence adds nothing over one signal or fixed weights: simplify C8 to the winner"
		}
	}
	return h, nil
}

// H3: several foci at once beat one focus at a time.
func H3(e *Env) (*HypReport, error) {
	h := &HypReport{ID: "H3", Title: "several foci at once beat one focus at a time", Endpoint: "S (tested in TV-on, as H2's; TV-off is reported, not tested)"}
	arms := append(armsList("T-multi", "T-single", "B0"), specialists()...)
	if notComputable(h, "on", e.missing("on", arms...)) {
		return h, nil
	}
	var err error
	var notes []string
	if h.Seeds, notes, err = e.usable("on", e.seedsOf("on", arms...)); err != nil {
		return nil, fmt.Errorf("H3: %w", err)
	}
	h.Lines = append(h.Lines, notes...)
	if len(h.Seeds) < 2 {
		return nil, fmt.Errorf("H3: fewer than 2 seeds have every arm and a usable normaliser")
	}
	multi, err := e.driveScores("T-multi", "on", h.Seeds)
	if err != nil {
		return nil, fmt.Errorf("H3: %w", err)
	}
	single, err := e.driveScores("T-single", "on", h.Seeds)
	if err != nil {
		return nil, fmt.Errorf("H3: %w", err)
	}
	c, err := compare("T-multi vs T-single", "S (TV-on)", score(multi), score(single), TwoSided, "T-multi higher", true)
	if err != nil {
		return nil, err
	}
	c.IQM = []ArmIQM{iqmStrata("T-multi", multi), iqmStrata("T-single", single)}
	h.Comparisons = append(h.Comparisons, c)
	if len(e.missing("off", arms...)) == 0 {
		offSeeds, _, uerr := e.usable("off", e.seedsOf("off", arms...))
		if uerr != nil {
			offSeeds = nil
		}
		m2, e1 := e.driveScores("T-multi", "off", offSeeds)
		s2, e2 := e.driveScores("T-single", "off", offSeeds)
		if e1 == nil && e2 == nil && len(offSeeds) >= 2 {
			if d, err := compare("T-multi vs T-single", "S (TV-off, descriptive)", score(m2), score(s2), TwoSided, "T-multi higher", true); err == nil {
				d.Descriptive = true
				h.Comparisons = append(h.Comparisons, d)
			}
		}
	}
	h.finish()
	if c := h.Comparisons[0]; c.Pass() {
		h.Verdict = "H3 HOLDS"
		h.Consequence = "several foci at once earn their place: keep T-multi"
	} else {
		h.Verdict = "H3 REFUTED: T-multi is not significantly above T-single"
		h.Consequence = "\"one or more\" adds nothing over one at a time: use T-single"
	}
	return h, nil
}

func specialists() []string {
	out := make([]string, len(drives))
	for i, d := range drives {
		out[i] = d.Specialist
	}
	return out
}

// hazardLevels are the judge accuracies of H4's trend test, in the order in which the gap is predicted to increase, and the two lowest, tested one by one.
var (
	trendLevels = []float64{0.9, 0.75, 0.6}
	lowLevels   = []float64{0.75, 0.6}
)

// H4: under a noisy judge, belief tracking commits fewer hazard misses than the hard top state, increasingly so as accuracy falls.
func H4(e *Env) (*HypReport, error) {
	h := &HypReport{ID: "H4", Title: "belief tracking commits fewer hazard misses than the judge's top state, increasingly as accuracy falls", Endpoint: "hazard-miss rate at kappa = 1; the per-seed gap (hard - belief) across a = 0.9, 0.75, 0.6"}
	if e.Haz == nil {
		h.Missing = []string{"h4.csv (seed,a,kappa,mode,hazard_miss)"}
		h.Verdict = "NOT COMPUTABLE: no h4.csv: the summary of step 1 has no noise-controlled judge and no hazard-miss column"
		return h, nil
	}
	cell := func(a float64, mode string) map[int]float64 {
		m := map[int]float64{}
		for _, r := range e.Haz.Rows {
			if r.A == a && r.Kappa == 1 && r.Mode == mode {
				m[r.Seed] = r.HazardMiss
			}
		}
		return m
	}
	var missing []string
	for _, a := range trendLevels {
		for _, mode := range []string{"belief", "hard"} {
			if len(cell(a, mode)) == 0 {
				missing = append(missing, fmt.Sprintf("a=%g kappa=1 %s", a, mode))
			}
		}
	}
	if len(missing) > 0 {
		h.Missing = missing
		h.Verdict = "NOT COMPUTABLE: h4.csv has no rows for " + strings.Join(missing, "; ")
		return h, nil
	}
	seedSet := map[int]bool{}
	for s := range cell(trendLevels[0], "belief") {
		seedSet[s] = true
	}
	for _, a := range trendLevels {
		for _, mode := range []string{"belief", "hard"} {
			for s := range seedSet {
				if _, ok := cell(a, mode)[s]; !ok {
					delete(seedSet, s)
				}
			}
		}
	}
	h.Seeds = sortedInts(seedSet)
	if len(h.Seeds) < 2 {
		return nil, fmt.Errorf("H4: fewer than 2 seeds have belief and hard at a = 0.9, 0.75 and 0.6")
	}
	vals := func(a float64, mode string) []float64 {
		c := cell(a, mode)
		out := make([]float64, len(h.Seeds))
		for i, s := range h.Seeds {
			out[i] = c[s]
		}
		return out
	}
	for _, a := range lowLevels {
		c, err := compare(fmt.Sprintf("belief vs hard at a=%g", a), "hazard-miss rate (kappa=1)", vals(a, "belief"), vals(a, "hard"), Less, "belief lower", false)
		if err != nil {
			return nil, err
		}
		h.Comparisons = append(h.Comparisons, c)
	}
	gaps := make([][]float64, len(h.Seeds))
	for i := range h.Seeds {
		for _, a := range trendLevels {
			gaps[i] = append(gaps[i], vals(a, "hard")[i]-vals(a, "belief")[i])
		}
	}
	pg, err := PageL(gaps)
	if err != nil {
		return nil, fmt.Errorf("H4: %w", err)
	}
	trendMedian := make([]string, len(trendLevels))
	for j, a := range trendLevels {
		col := make([]float64, len(h.Seeds))
		for i := range col {
			col[i] = gaps[i][j]
		}
		trendMedian[j] = fmt.Sprintf("a=%g: %+.4f", a, Median(col))
	}
	h.Comparisons = append(h.Comparisons, Comparison{Name: "gap (hard - belief) increases as a falls: Page's L", Metric: "per-seed gap", Alt: Greater,
		Raw: pg.P, HolmAll: nan(), Wanted: "gap increases as a falls", Direction: true, Page: &pg,
		Median: nan(), CI: CI{nan(), nan()}})
	h.finish()
	h.Lines = append(h.Lines, fmt.Sprintf("Page's L = %g over %d seeds (blocks) and %d accuracies (columns in the order 0.9, 0.75, 0.6), p = %s (%s). Median gap per accuracy: %s.", pg.L, pg.Blocks, pg.Columns, fmtP(pg.P), yesNo(pg.Exact, "exact", "normal approximation"), strings.Join(trendMedian, "; ")))
	h.Lines = append(h.Lines, e.hazardCells()...)

	levelsPass := h.Comparisons[0].Pass() && h.Comparisons[1].Pass()
	trendPass := h.Comparisons[2].Pass()
	switch {
	case levelsPass && trendPass:
		h.Verdict = "H4 HOLDS"
		h.Consequence = "belief tracking is needed, more so for a weaker judge: keep the belief in L1; take a* from design 6.3 as OpenJev's bar"
	case levelsPass:
		h.Verdict = "H4 LEVELS PASS, TREND FAILS"
		h.Consequence = "belief helps, but not increasingly so: keep the belief; report \"grows\" as unsupported"
	default:
		h.Verdict = "H4 REFUTED on the levels: belief is not significantly lower than hard at both a = 0.6 and a = 0.75"
		h.Consequence = "hard commitment is fine at these accuracies: drop the belief; keep the hazard question"
		if trendPass {
			h.Verdict += " (the trend test alone does not support H4)"
		}
	}
	return h, nil
}

// hazardCells describes every (a, kappa, mode) cell of h4.csv descriptively: the other cells are not tested.
func (e *Env) hazardCells() []string {
	type ck struct {
		a, k float64
		mode string
	}
	cells := map[ck][]float64{}
	for _, r := range e.Haz.Rows {
		k := ck{r.A, r.Kappa, r.Mode}
		cells[k] = append(cells[k], r.HazardMiss)
	}
	var keys []ck
	for k := range cells {
		keys = append(keys, k)
	}
	sort.Slice(keys, func(i, j int) bool {
		a, b := keys[i], keys[j]
		if a.a != b.a {
			return a.a > b.a
		}
		if a.k != b.k {
			return a.k < b.k
		}
		return a.mode < b.mode
	})
	out := []string{"Every cell of h4.csv, descriptively (not tested): median hazard-miss rate over seeds."}
	for _, k := range keys {
		out = append(out, fmt.Sprintf("  a=%g kappa=%g %s: median %.4f over %d seeds", k.a, k.k, k.mode, Median(cells[k]), len(cells[k])))
	}
	return out
}

// Sensitivity applies Holm across all primary tests of the four hypotheses (11 when every hypothesis is computable) and returns a
// note, with HolmAll set on every comparison. A result that passes within its hypothesis but not across all of them is flagged.
func Sensitivity(hs []*HypReport) []string {
	const primary = 11
	var all []*Comparison
	for _, h := range hs {
		if !h.Computable() {
			return []string{fmt.Sprintf("Sensitivity (Holm across all %d primary tests): NOT COMPUTABLE: %s has no result.", primary, h.ID)}
		}
		for i := range h.Comparisons {
			if !h.Comparisons[i].Descriptive {
				all = append(all, &h.Comparisons[i])
			}
		}
	}
	if len(all) != primary {
		return []string{fmt.Sprintf("Sensitivity (Holm across all primary tests): %d tests found, %d expected: not computed.", len(all), primary)}
	}
	p := make([]float64, len(all))
	for i, c := range all {
		p[i] = c.Raw
	}
	for i, a := range Holm(p) {
		all[i].HolmAll = a
	}
	out := []string{fmt.Sprintf("Sensitivity: Holm across all %d primary tests.", primary)}
	flagged := 0
	for _, c := range all {
		if c.Pass() && !c.PassAll() {
			out = append(out, fmt.Sprintf("  FLAG: %s passes within its hypothesis (Holm p=%s) but not across all %d tests (Holm p=%s).", c.Name, fmtP(c.Holm), primary, fmtP(c.HolmAll)))
			flagged++
		}
	}
	if flagged == 0 {
		out = append(out, "  No result passes only without the across-hypothesis correction.")
	}
	return out
}

func iqmOf(arm string, v []float64) ArmIQM {
	m, ci := StratifiedIQMCI("iqm "+arm, [][]float64{v})
	return ArmIQM{arm, m, ci}
}

func iqmStrata(arm string, strata [][]float64) ArmIQM {
	m, ci := StratifiedIQMCI("iqm drives "+arm, strata)
	return ArmIQM{arm, m, ci}
}

func intersect(a, b []int) []int {
	in := map[int]bool{}
	for _, x := range b {
		in[x] = true
	}
	var out []int
	for _, x := range a {
		if in[x] {
			out = append(out, x)
		}
	}
	return out
}

func contains(s []string, v string) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

func without(s []string, v string) []string {
	var out []string
	for _, x := range s {
		if x != v {
			out = append(out, x)
		}
	}
	return out
}

func yesNo(b bool, yes, no string) string {
	if b {
		return yes
	}
	return no
}
