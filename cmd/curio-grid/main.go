// Command curio-grid is experiment E1 of the LLM-designed state machine design: a seeded 24x24 world with hands, faces, a toy, a charger and a noisy TV,
// and the baseline agents that live in it. This step runs development seeds only; the pre-registration (PREREGISTRATION.md, configs.json) fixes what
// may be run and its hash goes into every output.
package main

import (
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

func main() {
	if err := run(os.Args[1:], os.Stdout); err != nil {
		fmt.Fprintln(os.Stderr, "curio-grid:", err)
		os.Exit(1)
	}
}

func run(args []string, out *os.File) error {
	fs := flag.NewFlagSet("curio-grid", flag.ContinueOnError)
	seedsF := fs.String("seeds", "dev", `"dev" for development seeds 0-9, or a comma list of development seeds`)
	agentsF := fs.String("agents", strings.Join(AgentNames, ","), `comma list of agents, or "h4" for the H4 judge sweep (TV off)`)
	outDir := fs.String("out", "", "directory for summary.csv and the per-step ledgers (required)")
	noLedger := fs.Bool("no-ledger", false, "write only the summary")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *outDir == "" {
		return fmt.Errorf("-out is required")
	}
	cfg, err := LoadConfig()
	if err != nil {
		return err
	}
	seeds, err := parseSeeds(cfg, *seedsF)
	if err != nil {
		return err
	}
	if err := os.MkdirAll(*outDir, 0o755); err != nil {
		return err
	}
	sf, err := os.Create(filepath.Join(*outDir, "summary.csv"))
	if err != nil {
		return err
	}
	defer sf.Close()
	if err := WriteSummaryHeader(sf); err != nil {
		return err
	}
	names := strings.Split(*agentsF, ",")
	tvs := []bool{true, false}
	if *agentsF == "h4" {
		names, tvs = H4Names(cfg), []bool{false}
	}
	start := time.Now()
	for _, seed := range seeds {
		for _, name := range names {
			for _, tv := range tvs {
				tvName := map[bool]string{true: "on", false: "off"}[tv]
				var led Ledger
				var cl *CSVLedger
				if !*noLedger {
					if cl, err = NewCSVLedger(*outDir, name, seed, tvName); err != nil {
						return err
					}
					led = cl
				}
				s, err := RunLife(cfg, name, seed, tv, led)
				if cl != nil {
					if cerr := cl.Close(); err == nil {
						err = cerr
					}
				}
				if err != nil {
					return err
				}
				if err := s.WriteRow(sf); err != nil {
					return err
				}
			}
		}
	}
	fmt.Fprintf(out, "%d seeds, %d agents, %d TV condition(s) in %s; output in %s\n", len(seeds), len(names), len(tvs), time.Since(start).Round(time.Millisecond), *outDir)
	return nil
}

// parseSeeds returns the seeds to run and refuses every seed that is not a development seed.
func parseSeeds(cfg *Config, s string) ([]int, error) {
	if s == "dev" {
		return cfg.Seeds.Development, nil
	}
	var out []int
	for _, f := range strings.Split(s, ",") {
		v, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil {
			return nil, fmt.Errorf("seed %q: %w", f, err)
		}
		if !cfg.IsDevelopment(v) {
			return nil, fmt.Errorf("seed %d is not a development seed: only the development seeds may be run before the pre-registered amendments and review", v)
		}
		out = append(out, v)
	}
	return out, nil
}
