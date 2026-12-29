package main

import (
	"fmt"
	"io"
)

// Summary is the metrics of one life (pre-registration, metrics section).
type Summary struct {
	Agent, Seed, TV         string
	Steps, Coverage         int
	TVShare                 float64
	MNov, MSkill, MVal, MEn float64
	Falls, Reflexes, Bumps  int
	ToySolved               int
	Quarter                 int
}

// Ledger receives one record per step.
type Ledger interface {
	Step(step int, pos Point, a Action, l Label, res Result, energy float64, probe float64, nearTV bool) error
}

// RunLife plays one life of agent name on seed. led may be nil.
func RunLife(cfg *Config, name string, seed int, tvOn bool, led Ledger) (Summary, error) {
	ag, err := NewAgent(name, cfg, nil)
	if err != nil {
		return Summary{}, err
	}
	w := NewWorld(cfg.World, seed, tvOn)
	mem := NewMemory(cfg.World.Size)
	body := &Body{Mem: mem, Rng: NewRng(uint64(seed), 100+nameHash(name)), Toy: NewToyQ(cfg.Agents["toyPolicy"], cfg.World.Size), Cfg: cfg}
	judge := NewMemory(cfg.World.Size) // the runner's own count of what was seen, so coverage does not depend on what an agent remembers
	tvName := "off"
	if tvOn {
		tvName = "on"
	}
	s := Summary{Agent: name, Seed: fmt.Sprint(seed), TV: tvName, Steps: cfg.World.LifeSteps}
	q0 := cfg.World.LifeSteps * 3 / 4
	s.Quarter = q0
	obs := w.Observe()
	var covQ0, quarterSteps, tvSteps, enSteps int
	var probeSum float64
	var probes int
	probe := -1.0
	for step := 0; step < cfg.World.LifeSteps; step++ {
		obs.Probe = probe
		body.Obs = &obs
		mem.Update(&obs)
		judge.Update(&obs)
		if step == q0 {
			covQ0 = judge.Coverage()
		}
		act, lab := ag.Act(body)
		res := w.Step(act)
		near := w.NearTV(w.Agent)
		if near {
			tvSteps++
		}
		if step >= q0 {
			quarterSteps++
			s.MVal += res.Valence
			if w.Energy >= cfg.World.EnergyLow {
				enSteps++
			}
		}
		if res.ToySolved {
			s.ToySolved++
		}
		if led != nil {
			if err := led.Step(step, obs.Pos, act, lab, res, w.Energy, probe, near); err != nil {
				return s, err
			}
		}
		if (step+1)%cfg.World.ProbeEvery == 0 {
			probe = body.Toy.Probe(cfg.World.ProbeMaxSteps)
			if step+1 > q0 {
				probeSum += probe
				probes++
			}
		}
		obs = w.Observe()
		obs.Reward, obs.ToySolved = res.Valence, res.ToySolved
	}
	judge.Update(&obs)
	s.Coverage = judge.Coverage()
	s.MNov = float64(s.Coverage - covQ0)
	s.TVShare = float64(tvSteps) / float64(cfg.World.LifeSteps)
	s.MVal = s.MVal / float64(quarterSteps) * 1000
	s.MEn = float64(enSteps) / float64(quarterSteps)
	if probes > 0 {
		s.MSkill = probeSum / float64(probes)
	}
	s.Falls, s.Reflexes, s.Bumps = w.Falls, w.Reflexes, w.Bumps
	return s, nil
}

func nameHash(s string) uint64 {
	var h uint64
	for _, c := range s {
		h = h*131 + uint64(c)
	}
	return h
}

// WriteSummaryHeader writes the column names of summary rows.
func WriteSummaryHeader(w io.Writer) error {
	_, err := fmt.Fprintf(w, "# prereg_sha256=%s\nagent,seed,tv,steps,coverage,tv_share,m_nov,m_skill,m_val,m_en,falls,reflex_stops,bumps,toy_solved\n", PreregSHA())
	return err
}

// WriteRow writes the summary as a CSV row.
func (s Summary) WriteRow(w io.Writer) error {
	_, err := fmt.Fprintf(w, "%s,%s,%s,%d,%d,%.6f,%.1f,%.4f,%.4f,%.4f,%d,%d,%d,%d\n", s.Agent, s.Seed, s.TV, s.Steps, s.Coverage, s.TVShare, s.MNov, s.MSkill, s.MVal, s.MEn, s.Falls, s.Reflexes, s.Bumps, s.ToySolved)
	return err
}
