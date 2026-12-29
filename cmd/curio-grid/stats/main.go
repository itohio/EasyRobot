// Command stats runs the pre-registered statistics of experiment E1 (curio-grid) over the output of cmd/curio-grid:
// the paired Wilcoxon signed-rank tests with Holm correction, the bootstrap effect sizes, the H1 non-inferiority check
// and manipulation check, and Page's L trend test of H4 (design 5.4; cmd/curio-grid/PREREGISTRATION.md). It reads the
// summary.csv of a run, optionally an h4.csv and the per-step ledgers, and writes one report per hypothesis.
//
//	stats -summary dev/summary.csv -out dev/stats
//
// It refuses seeds that are not development seeds unless -confirmatory is given (and then refuses development seeds),
// and a summary whose pre-registration hash is not that of PREREGISTRATION.md and configs.json.
package main

import (
	"flag"
	"fmt"
	"os"
	"strings"
)

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "stats:", err)
		os.Exit(1)
	}
}

func run(args []string, out *os.File) error {
	fs := flag.NewFlagSet("stats", flag.ContinueOnError)
	summaryF := fs.String("summary", "", "summary.csv of a curio-grid run (required)")
	h4F := fs.String("h4", "", "h4.csv: seed,a,kappa,mode,hazard_miss (the H4 input; without it H4 is not computable)")
	ledgersF := fs.String("ledgers", "", "directory of per-step ledgers (*.csv.gz) for the arbiter switch guard")
	outF := fs.String("out", "", "directory for the reports (required)")
	configsF := fs.String("configs", "../configs.json", "configs.json of the pre-registration")
	preregF := fs.String("prereg", "../PREREGISTRATION.md", "PREREGISTRATION.md")
	confF := fs.Bool("confirmatory", false, "the data is confirmatory (seeds 1000-1049); default is development seeds 0-9 only")
	exclF := fs.Bool("exclude-undefined-normaliser", false, "drop the seeds on which a drive normaliser (Spec-d minus B0) is zero from S, and report it as a deviation; without it such a seed is an error")
	aliasF := fs.String("alias", "", `stand-ins for arms that do not exist yet, "T-multi=B5,T-PE=B3": the reports are marked as not a result`)
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *summaryF == "" || *outF == "" {
		return fmt.Errorf("-summary and -out are required")
	}
	pre, err := LoadPrereg(*configsF, *preregF)
	if err != nil {
		return err
	}
	sum, err := ReadSummary(*summaryF)
	if err != nil {
		return err
	}
	if sum.Hash != pre.Hash {
		return fmt.Errorf("%s was made under pre-registration %s, but %s and %s hash to %s: the pre-registration changed after the run (an amendment), or these are other files", *summaryF, sum.Hash, *configsF, *preregF, pre.Hash)
	}
	if err := pre.CheckSeeds(sum.Seeds(), *confF); err != nil {
		return err
	}
	env := &Env{Sum: sum, Alias: map[string]string{}, ExcludeUndefined: *exclF}
	if *aliasF != "" {
		for _, kv := range strings.Split(*aliasF, ",") {
			p := strings.SplitN(kv, "=", 2)
			if len(p) != 2 || p[0] == "" || p[1] == "" {
				return fmt.Errorf("-alias: %q is not name=agent", kv)
			}
			env.Alias[p[0]] = p[1]
		}
	}
	if *h4F != "" {
		if env.Haz, err = ReadHazard(*h4F); err != nil {
			return err
		}
		if env.Haz.Hash != pre.Hash {
			return fmt.Errorf("%s was made under pre-registration %s, not %s", *h4F, env.Haz.Hash, pre.Hash)
		}
		var seeds []int
		for _, r := range env.Haz.Rows {
			seeds = append(seeds, r.Seed)
		}
		if err := pre.CheckSeeds(seeds, *confF); err != nil {
			return fmt.Errorf("%s: %w", *h4F, err)
		}
	}
	var hs []*HypReport
	for _, f := range []func(*Env) (*HypReport, error){H1, H2, H3, H4} {
		h, err := f(env)
		if err != nil {
			return err
		}
		hs = append(hs, h)
	}
	sens := Sensitivity(hs)
	run := &Run{PreregSHA: pre.Hash, Summary: *summaryF, Confirmatory: *confF, Alias: env.Alias, Dev: pre.Development}
	var ledgers []LedgerGuard
	if *ledgersF != "" {
		if ledgers, err = ReadLedgerGuards(*ledgersF); err != nil {
			return err
		}
	}
	paths, err := WriteReports(*outF, run, hs, sens, run.GuardReport(sum, ledgers, *ledgersF))
	if err != nil {
		return err
	}
	for _, h := range hs {
		fmt.Fprintf(out, "%s: %s\n", h.ID, h.Verdict)
	}
	fmt.Fprintf(out, "%d files in %s\n", len(paths), *outF)
	return nil
}
