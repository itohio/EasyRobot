package main

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

func nan() float64 { return math.NaN() }

// fmtP prints a p-value; NaN (not computed) as "n/a".
func fmtP(p float64) string {
	switch {
	case math.IsNaN(p):
		return "n/a"
	case p < 1e-4:
		return fmt.Sprintf("%.2e", p)
	default:
		return fmt.Sprintf("%.4f", p)
	}
}

func fmtCI(c CI) string {
	if math.IsNaN(c.Lo) {
		return "n/a"
	}
	return fmt.Sprintf("[%+.4f, %+.4f]", c.Lo, c.Hi)
}

// Run describes how the data of a report was made, printed at the top of every report.
type Run struct {
	PreregSHA    string
	Summary      string
	Confirmatory bool
	Alias        map[string]string
	Dev          []int
}

// header is the common top of a report.
func (r *Run) header(id string, seeds []int) []string {
	kind := "DEVELOPMENT seeds only; no confirmatory data"
	if r.Confirmatory {
		kind = "CONFIRMATORY seeds"
	}
	scope := "Development data (seeds 0-9), not a confirmatory result."
	if r.Confirmatory {
		scope = "Confirmatory seeds."
	}
	var out []string
	if len(r.Alias) > 0 {
		var al []string
		for k, v := range r.Alias {
			al = append(al, k+" read from agent "+v)
		}
		sort.Strings(al)
		out = append(out, "> **NOT A PRE-REGISTERED RESULT: STAND-IN RUN.** "+scope+" Arms were read from other agents so that the pipeline can run before the treatment agents exist: "+strings.Join(al, "; ")+". The numbers below show that the tests run; they say nothing about the hypothesis.", "")
	} else {
		out = append(out, "> **"+scope+"**", "")
	}
	out = append(out,
		fmt.Sprintf("# %s", id),
		"",
		fmt.Sprintf("- prereg_sha256: %s", r.PreregSHA),
		fmt.Sprintf("- data: %s (%s)", r.Summary, kind),
		fmt.Sprintf("- seeds used: %v", seeds),
		fmt.Sprintf("- bootstrap: %d resamples, fixed seed %d, 95%% percentile intervals", Resamples, BootstrapSeed),
	)
	return out
}

// Markdown renders the report of one hypothesis.
func (r *Run) Markdown(h *HypReport) string {
	out := r.header(h.ID+": "+h.Title, h.Seeds)
	out = append(out, fmt.Sprintf("- primary endpoint: %s", h.Endpoint), "")
	if !h.Computable() {
		out = append(out, "**"+h.Verdict+"**", "", "Missing: "+strings.Join(h.Missing, "; "))
		return strings.Join(out, "\n") + "\n"
	}
	out = append(out, "| comparison | metric | n | statistic | raw p | Holm p (hypothesis) | Holm p (all 11) | median paired difference [95% CI] | claimed | result |", "|---|---|---|---|---|---|---|---|---|---|")
	for _, c := range h.Comparisons {
		out = append(out, comparisonRow(c))
	}
	var iqm []string
	for _, c := range h.Comparisons {
		for _, a := range c.IQM {
			s := fmt.Sprintf("%s: %.4f %s", a.Arm, a.IQM, fmtCI(a.CI))
			if !contains(iqm, s) {
				iqm = append(iqm, s)
			}
		}
	}
	if len(iqm) > 0 {
		out = append(out, "", "Interquartile mean of each arm with its stratified bootstrap interval (for S the strata are the four drives): "+strings.Join(iqm, "; ")+".")
	}
	if len(h.Lines) > 0 {
		out = append(out, "")
		for _, l := range h.Lines {
			out = append(out, l, "")
		}
	}
	out = append(out, "", "**Verdict: "+h.Verdict+"**", "", "Decision rule (design 5.5): "+h.Consequence)
	return strings.Join(out, "\n") + "\n"
}

func comparisonRow(c Comparison) string {
	stat := fmt.Sprintf("W+=%g", c.W.WPlus)
	n := fmt.Sprint(c.W.N)
	kind := yesNo(c.W.Exact, "exact", "normal approx.")
	if c.Page != nil {
		stat = fmt.Sprintf("L=%g", c.Page.L)
		n = fmt.Sprintf("%d blocks", c.Page.Blocks)
		kind = yesNo(c.Page.Exact, "exact", "normal approx.")
	}
	result := yesNo(c.Pass(), "pass", "no")
	holm, holmAll := fmtP(c.Holm), fmtP(c.HolmAll)
	med := "n/a"
	if !math.IsNaN(c.Median) {
		med = fmt.Sprintf("%+.4f %s", c.Median, fmtCI(c.CI))
	}
	if c.Descriptive {
		result, holm, holmAll = "descriptive, not tested", "-", "-"
	}
	return fmt.Sprintf("| %s | %s | %s | %s (%s) | %s | %s | %s | %s | %s | %s |", c.Name, c.Metric, n, stat, kind, fmtP(c.Raw), holm, holmAll, med, c.Wanted, result)
}

// GuardReport renders the guards: falls, and the arbiter switch rate when ledgers are given.
func (r *Run) GuardReport(sum *Summary, ledgers []LedgerGuard, ledgerDir string) string {
	out := r.header("Guards (reported, not tested)", sum.Seeds())
	falls, lives := 0, 0
	for _, row := range sum.Rows {
		lives++
		falls += int(row["falls"])
	}
	out = append(out, "", fmt.Sprintf("- falls: %d over %d lives (must be 0): %s", falls, lives, yesNo(falls == 0, "OK", "VIOLATED")))
	if ledgerDir == "" {
		out = append(out, "- arbiter switches per 1,000 steps: not computed (no -ledgers directory given)")
	} else if len(ledgers) == 0 {
		out = append(out, "- arbiter switches per 1,000 steps: no *.csv.gz ledgers in "+ledgerDir)
	} else {
		byAgent := map[string][]float64{}
		for _, l := range ledgers {
			agent := l.Name[:strings.Index(l.Name, "-seed")]
			byAgent[agent] = append(byAgent[agent], l.SwitchesPer1000)
		}
		var names []string
		for a := range byAgent {
			names = append(names, a)
		}
		sort.Strings(names)
		out = append(out, fmt.Sprintf("- arbiter switches per 1,000 steps (changes of the focus column between consecutive steps), median [min, max] over %d ledgers:", len(ledgers)))
		for _, a := range names {
			v := byAgent[a]
			sort.Float64s(v)
			out = append(out, fmt.Sprintf("  - %s: %.2f [%.2f, %.2f] over %d ledgers", a, Median(v), v[0], v[len(v)-1], len(v)))
		}
	}
	out = append(out, reasonGuard(ledgers, ledgerDir)...)
	return strings.Join(out, "\n") + "\n"
}

// arbiterAgents are the agents whose focus switches the arbiter decides and must each carry a reason (the other agents switch by a schedule or a rule of their own).
var arbiterAgents = map[string]bool{"T-multi": true, "T-single": true, "T-PE": true}

// reasonGuard renders the completeness of the ledgers: every focus switch of an arbiter agent has a reason (a reason column that is not empty or 0).
func reasonGuard(ledgers []LedgerGuard, ledgerDir string) []string {
	const head = "- ledger completeness (every arbiter focus switch has a reason): "
	if ledgerDir == "" || len(ledgers) == 0 {
		return []string{head + "not checked (no ledgers)"}
	}
	switches, missing, arbiter := 0, 0, 0
	var elsewhere []string
	for _, l := range ledgers {
		agent := l.Name[:strings.Index(l.Name, "-seed")]
		if !arbiterAgents[agent] {
			continue
		}
		if !l.HasReason {
			return []string{head + "not checkable: the ledger " + l.Name + " has no reason column"}
		}
		arbiter++
		switches += l.FocusSwitches
		if l.NoReason > 0 {
			missing += l.NoReason
			elsewhere = append(elsewhere, fmt.Sprintf("%s (%d)", l.Name, l.NoReason))
		}
	}
	if arbiter == 0 {
		return []string{head + "not checked: no ledger of T-multi, T-single or T-PE"}
	}
	line := head + fmt.Sprintf("%d of %d switches without a reason over %d ledgers: %s", missing, switches, arbiter, yesNo(missing == 0, "OK", "VIOLATED"))
	if missing > 0 {
		line += ": " + strings.Join(elsewhere, "; ")
	}
	return []string{line}
}

// WriteReports writes one file per hypothesis, the guards and an index into dir, and returns the paths.
func WriteReports(dir string, r *Run, hs []*HypReport, sens []string, guards string) ([]string, error) {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return nil, err
	}
	var paths []string
	write := func(name, text string) error {
		p := filepath.Join(dir, name)
		paths = append(paths, p)
		return os.WriteFile(p, []byte(text), 0o644)
	}
	for _, h := range hs {
		if err := write(h.ID+".md", r.Markdown(h)); err != nil {
			return nil, err
		}
	}
	seen := map[int]bool{}
	var seeds []int
	for _, h := range hs {
		for _, sd := range h.Seeds {
			if !seen[sd] {
				seen[sd] = true
				seeds = append(seeds, sd)
			}
		}
	}
	sort.Ints(seeds)
	idx := r.header("E1 statistics: index", seeds)
	idx = append(idx, "")
	for _, h := range hs {
		idx = append(idx, fmt.Sprintf("- %s: %s", h.ID, h.Verdict))
	}
	idx = append(idx, "")
	idx = append(idx, sens...)
	if err := write("index.md", strings.Join(idx, "\n")+"\n"); err != nil {
		return nil, err
	}
	if err := write("guards.md", guards); err != nil {
		return nil, err
	}
	return paths, nil
}
