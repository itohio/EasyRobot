package main

import (
	"bufio"
	"compress/gzip"
	"crypto/sha256"
	"encoding/csv"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
)

// key identifies one life: an agent on a seed in a TV condition ("on" or "off").
type key struct {
	agent string
	seed  int
	tv    string
}

// Summary is step 1's summary.csv: one row of metrics per life.
type Summary struct {
	Hash string // the "# prereg_sha256=" header
	Rows map[key]map[string]float64
}

// summaryColumns are the columns of summary.csv that must be there, read by name (the program adds columns, such as cov_gain_q4 and
// hazard_miss, and every one after agent, seed and tv is read as a number).
var summaryColumns = []string{"steps", "coverage", "tv_share", "m_nov", "m_skill", "m_val", "m_en", "falls", "reflex_stops", "bumps", "toy_solved"}

// readTable reads a CSV file under a "# prereg_sha256=<hex>" line and returns the hash and the records, header first.
func readTable(path string) (hash string, records [][]string, err error) {
	f, err := os.Open(path)
	if err != nil {
		return "", nil, err
	}
	defer f.Close()
	return readTableFrom(f, path)
}

func readTableFrom(r io.Reader, name string) (hash string, records [][]string, err error) {
	br := bufio.NewReader(r)
	line, err := br.ReadString('\n')
	if err != nil && line == "" {
		return "", nil, fmt.Errorf("%s: empty", name)
	}
	const tag = "# prereg_sha256="
	if !strings.HasPrefix(line, tag) {
		return "", nil, fmt.Errorf("%s: the first line is not a %q header", name, tag)
	}
	hash = strings.TrimSpace(strings.Fields(line[len(tag):])[0])
	cr := csv.NewReader(br)
	cr.FieldsPerRecord = -1
	records, err = cr.ReadAll()
	if err != nil {
		return "", nil, fmt.Errorf("%s: %w", name, err)
	}
	if len(records) == 0 {
		return "", nil, fmt.Errorf("%s: no header row", name)
	}
	return hash, records, nil
}

// ReadSummary parses summary.csv.
func ReadSummary(path string) (*Summary, error) {
	hash, recs, err := readTable(path)
	if err != nil {
		return nil, err
	}
	head := recs[0]
	col := map[string]int{}
	for i, h := range head {
		col[h] = i
	}
	for _, need := range append([]string{"agent", "seed", "tv"}, summaryColumns...) {
		if _, ok := col[need]; !ok {
			return nil, fmt.Errorf("%s: no column %q (columns are %s)", path, need, strings.Join(head, ","))
		}
	}
	s := &Summary{Hash: hash, Rows: map[key]map[string]float64{}}
	for n, rec := range recs[1:] {
		if len(rec) != len(head) {
			return nil, fmt.Errorf("%s: row %d has %d fields, want %d", path, n+2, len(rec), len(head))
		}
		seed, err := strconv.Atoi(rec[col["seed"]])
		if err != nil {
			return nil, fmt.Errorf("%s: row %d: seed %q", path, n+2, rec[col["seed"]])
		}
		k := key{rec[col["agent"]], seed, rec[col["tv"]]}
		if _, dup := s.Rows[k]; dup {
			return nil, fmt.Errorf("%s: row %d repeats %s seed %d tv %s", path, n+2, k.agent, k.seed, k.tv)
		}
		row := map[string]float64{}
		for i, h := range head {
			if h == "agent" || h == "seed" || h == "tv" {
				continue
			}
			v, err := strconv.ParseFloat(rec[i], 64)
			if err != nil {
				return nil, fmt.Errorf("%s: row %d: %s %q", path, n+2, h, rec[i])
			}
			row[h] = v
		}
		s.Rows[k] = row
	}
	return s, nil
}

// Seeds returns the sorted seeds in the summary.
func (s *Summary) Seeds() []int {
	set := map[int]bool{}
	for k := range s.Rows {
		set[k.seed] = true
	}
	return sortedInts(set)
}

func sortedInts(set map[int]bool) []int {
	var out []int
	for v := range set {
		out = append(out, v)
	}
	sort.Ints(out)
	return out
}

// HazardRow is one seed's hazard-miss rate under one judge accuracy a, confidence scale kappa and executor mode.
type HazardRow struct {
	Seed       int
	A, Kappa   float64
	Mode       string // "belief" or "hard"
	HazardMiss float64
}

// Hazard is the H4 input.
type Hazard struct {
	Rows []HazardRow
}

var hazardAgent = regexp.MustCompile(`^H4-(belief|hard)-a([0-9.]+)-k([0-9.]+)$`)

// HazardFromSummary reads the H4 cells from the summary: the lives of the agents named H4-<belief|hard>-a<a>-k<kappa> (T-multi with the
// noise-controlled judge, TV off), whose hazard_miss column is the hazard-miss rate of the life. It returns nil when there are none.
func HazardFromSummary(s *Summary) (*Hazard, error) {
	var h Hazard
	for k, row := range s.Rows {
		m := hazardAgent.FindStringSubmatch(k.agent)
		if m == nil {
			continue
		}
		a, e1 := strconv.ParseFloat(m[2], 64)
		kappa, e2 := strconv.ParseFloat(m[3], 64)
		if e1 != nil || e2 != nil {
			return nil, fmt.Errorf("agent %q: a or kappa is not a number", k.agent)
		}
		miss, ok := row["hazard_miss"]
		if !ok {
			return nil, fmt.Errorf("agent %s has no hazard_miss column", k.agent)
		}
		if miss < 0 {
			return nil, fmt.Errorf("agent %s seed %d: hazard_miss is %g, the value for a life with no judge", k.agent, k.seed, miss)
		}
		h.Rows = append(h.Rows, HazardRow{k.seed, a, kappa, m[1], miss})
	}
	if len(h.Rows) == 0 {
		return nil, nil
	}
	sort.Slice(h.Rows, func(i, j int) bool {
		a, b := h.Rows[i], h.Rows[j]
		if a.A != b.A {
			return a.A < b.A
		}
		if a.Kappa != b.Kappa {
			return a.Kappa < b.Kappa
		}
		if a.Mode != b.Mode {
			return a.Mode < b.Mode
		}
		return a.Seed < b.Seed
	})
	return &h, nil
}

// Prereg is the part of configs.json this program needs and the hash of the pre-registration files.
type Prereg struct {
	Hash         string
	Development  []int
	Confirmatory []int
	GapFloor     map[string]float64 // metrics.gapFloor: the smallest gap S divides by, per drive
}

// LoadPrereg reads configs.json and PREREGISTRATION.md; the hash is the one step 1 writes into its outputs: SHA-256 of
// the pre-registration file followed by the configs.
func LoadPrereg(configs, prereg string) (*Prereg, error) {
	cj, err := os.ReadFile(configs)
	if err != nil {
		return nil, err
	}
	pm, err := os.ReadFile(prereg)
	if err != nil {
		return nil, err
	}
	var c struct {
		Seeds struct {
			Development  []int `json:"development"`
			Confirmatory []int `json:"confirmatory"`
		} `json:"seeds"`
		Metrics struct {
			GapFloor map[string]float64 `json:"gapFloor"`
		} `json:"metrics"`
	}
	if err := json.Unmarshal(cj, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", configs, err)
	}
	for _, d := range drives {
		if c.Metrics.GapFloor[d.Floor] <= 0 {
			return nil, fmt.Errorf("%s: metrics.gapFloor.%s is missing or not positive", configs, d.Floor)
		}
	}
	h := sha256.New()
	h.Write(pm)
	h.Write(cj)
	return &Prereg{Hash: hex.EncodeToString(h.Sum(nil)), Development: c.Seeds.Development, Confirmatory: c.Seeds.Confirmatory, GapFloor: c.Metrics.GapFloor}, nil
}

// CheckSeeds refuses a seed list that is not wholly development seeds (or, with confirmatory set, wholly confirmatory
// seeds): the development outputs are the only ones this step may be run on.
func (p *Prereg) CheckSeeds(seeds []int, confirmatory bool) error {
	allowed := p.Development
	kind := "development"
	if confirmatory {
		allowed, kind = p.Confirmatory, "confirmatory"
	}
	ok := map[int]bool{}
	for _, s := range allowed {
		ok[s] = true
	}
	for _, s := range seeds {
		if !ok[s] {
			return fmt.Errorf("seed %d is not a %s seed: this run is %s only (a confirmatory run needs -confirmatory and confirmatory seeds only)", s, kind, kind)
		}
	}
	return nil
}

// LedgerGuard is the arbiter switch rate of one ledger file.
type LedgerGuard struct {
	Name            string
	Steps           int
	FocusSwitches   int
	SwitchesPer1000 float64
	HasReason       bool // the ledger has a reason column
	NoReason        int  // focus switches whose reason is empty or 0
}

// ReadLedgerGuards reads every *.csv.gz ledger in dir (the per-step files of step 1, columns step,x,y,action,state,focus,...)
// and counts the changes of the focus column between consecutive steps.
func ReadLedgerGuards(dir string) ([]LedgerGuard, error) {
	files, err := filepath.Glob(filepath.Join(dir, "*.csv.gz"))
	if err != nil {
		return nil, err
	}
	sort.Strings(files)
	var out []LedgerGuard
	for _, f := range files {
		if strings.HasSuffix(f, ".focus.csv.gz") { // the per-decision companion file, not a per-step ledger
			continue
		}
		g, err := ledgerGuard(f)
		if err != nil {
			return nil, err
		}
		out = append(out, g)
	}
	return out, nil
}

func ledgerGuard(path string) (LedgerGuard, error) {
	f, err := os.Open(path)
	if err != nil {
		return LedgerGuard{}, err
	}
	defer f.Close()
	zr, err := gzip.NewReader(f)
	if err != nil {
		return LedgerGuard{}, fmt.Errorf("%s: %w", path, err)
	}
	defer zr.Close()
	_, recs, err := readTableFrom(zr, path)
	if err != nil {
		return LedgerGuard{}, err
	}
	focus, reason := -1, -1
	for i, h := range recs[0] {
		switch h {
		case "focus":
			focus = i
		case "reason":
			reason = i
		}
	}
	if focus < 0 {
		return LedgerGuard{}, fmt.Errorf("%s: no focus column", path)
	}
	g := LedgerGuard{Name: strings.TrimSuffix(filepath.Base(path), ".csv.gz"), HasReason: reason >= 0}
	prev := ""
	for i, rec := range recs[1:] {
		if focus >= len(rec) {
			return LedgerGuard{}, fmt.Errorf("%s: row %d is short", path, i+2)
		}
		if i > 0 && rec[focus] != prev {
			g.FocusSwitches++
			if reason >= 0 && (reason >= len(rec) || rec[reason] == "" || rec[reason] == "0") {
				g.NoReason++
			}
		}
		prev = rec[focus]
		g.Steps++
	}
	if g.Steps > 0 {
		g.SwitchesPer1000 = float64(g.FocusSwitches) / float64(g.Steps) * 1000
	}
	return g, nil
}
