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

// summaryColumns are the numeric columns of summary.csv after agent, seed and tv.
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
		for _, c := range summaryColumns {
			v, err := strconv.ParseFloat(rec[col[c]], 64)
			if err != nil {
				return nil, fmt.Errorf("%s: row %d: %s %q", path, n+2, c, rec[col[c]])
			}
			row[c] = v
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

// Hazard is the H4 input: seed, a, kappa, mode, hazard_miss. Step 1 does not produce it (it has no judge and no
// treatment agent); the agent step that adds the noise-controlled judge does.
type Hazard struct {
	Hash string
	Rows []HazardRow
}

// ReadHazard parses an h4.csv.
func ReadHazard(path string) (*Hazard, error) {
	hash, recs, err := readTable(path)
	if err != nil {
		return nil, err
	}
	want := []string{"seed", "a", "kappa", "mode", "hazard_miss"}
	if strings.Join(recs[0], ",") != strings.Join(want, ",") {
		return nil, fmt.Errorf("%s: header is %s, want %s", path, strings.Join(recs[0], ","), strings.Join(want, ","))
	}
	h := &Hazard{Hash: hash}
	for n, rec := range recs[1:] {
		if len(rec) != len(want) {
			return nil, fmt.Errorf("%s: row %d has %d fields, want %d", path, n+2, len(rec), len(want))
		}
		seed, e1 := strconv.Atoi(rec[0])
		a, e2 := strconv.ParseFloat(rec[1], 64)
		kappa, e3 := strconv.ParseFloat(rec[2], 64)
		miss, e4 := strconv.ParseFloat(rec[4], 64)
		if e1 != nil || e2 != nil || e3 != nil || e4 != nil || (rec[3] != "belief" && rec[3] != "hard") {
			return nil, fmt.Errorf("%s: row %d is not seed,a,kappa,belief|hard,hazard_miss: %v", path, n+2, rec)
		}
		h.Rows = append(h.Rows, HazardRow{seed, a, kappa, rec[3], miss})
	}
	return h, nil
}

// Prereg is the part of configs.json this program needs and the hash of the pre-registration files.
type Prereg struct {
	Hash         string
	Development  []int
	Confirmatory []int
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
	}
	if err := json.Unmarshal(cj, &c); err != nil {
		return nil, fmt.Errorf("%s: %w", configs, err)
	}
	h := sha256.New()
	h.Write(pm)
	h.Write(cj)
	return &Prereg{Hash: hex.EncodeToString(h.Sum(nil)), Development: c.Seeds.Development, Confirmatory: c.Seeds.Confirmatory}, nil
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
	focus := -1
	for i, h := range recs[0] {
		if h == "focus" {
			focus = i
		}
	}
	if focus < 0 {
		return LedgerGuard{}, fmt.Errorf("%s: no focus column", path)
	}
	g := LedgerGuard{Name: strings.TrimSuffix(filepath.Base(path), ".csv.gz")}
	prev := ""
	for i, rec := range recs[1:] {
		if focus >= len(rec) {
			return LedgerGuard{}, fmt.Errorf("%s: row %d is short", path, i+2)
		}
		if i > 0 && rec[focus] != prev {
			g.FocusSwitches++
		}
		prev = rec[focus]
		g.Steps++
	}
	if g.Steps > 0 {
		g.SwitchesPer1000 = float64(g.FocusSwitches) / float64(g.Steps) * 1000
	}
	return g, nil
}
