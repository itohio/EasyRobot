package main

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

//go:embed configs.json
var configsJSON []byte

//go:embed PREREGISTRATION.md
var preregMD []byte

// PreregSHA is the SHA-256 of the pre-registration file and the configs, in that order; every ledger and summary carries it.
func PreregSHA() string {
	h := sha256.New()
	h.Write(preregMD)
	h.Write(configsJSON)
	return hex.EncodeToString(h.Sum(nil))
}

// WorldCfg is the "world" block of configs.json.
type WorldCfg struct {
	Size          int     `json:"size"`
	LifeSteps     int     `json:"lifeSteps"`
	ProbeEvery    int     `json:"probeEvery"`
	ProbeStarts   int     `json:"probeStarts"`
	ProbeMaxSteps int     `json:"probeMaxSteps"`
	Hands         int     `json:"hands"`
	Faces         int     `json:"faces"`
	EvilFaces     int     `json:"evilFaces"`
	Cooldown      int     `json:"cooldownSteps"`
	EvilFeatureP  float64 `json:"evilFeatureP"`
	GoodFeatureP  float64 `json:"goodFeatureP"`
	EnergyStart   float64 `json:"energyStart"`
	EnergyDrain   float64 `json:"energyDrain"`
	ChargerGain   float64 `json:"chargerGain"`
	EnergyLow     float64 `json:"energyLow"`
	EnergySet     float64 `json:"energySetpoint"`
	ViewRadius    int     `json:"viewRadius"`
	TVColours     int     `json:"tvColours"`
	CliffStrips   int     `json:"cliffStrips"`
}

// Tunable is a hyperparameter with its search range and its starting value.
type Tunable struct {
	Range   [2]float64 `json:"range"`
	Default float64    `json:"default"`
}

// AgentCfg is one agent's block of configs.json.
type AgentCfg struct {
	Role    string             `json:"role"`
	Tunable map[string]Tunable `json:"tunable"`
	Fixed   map[string]float64 `json:"fixed"`
	Uses    string             `json:"uses"`
	Mode    string             `json:"mode"`
	Flag    float64            `json:"predictionError"`
}

// Value is the parameter name: the tunable's default, else the fixed value.
func (a AgentCfg) Value(name string) float64 {
	if t, ok := a.Tunable[name]; ok {
		return t.Default
	}
	v, ok := a.Fixed[name]
	if !ok {
		panic("configs.json: no parameter " + name)
	}
	return v
}

// Config is configs.json.
type Config struct {
	Seeds struct {
		Development  []int `json:"development"`
		Confirmatory []int `json:"confirmatory"`
	} `json:"seeds"`
	World  WorldCfg            `json:"world"`
	Agents map[string]AgentCfg `json:"agents"`
	Judge  JudgeCfg            `json:"judge"`
}

// JudgeCfg is the "judge" block of configs.json.
type JudgeCfg struct {
	Accuracies []float64 `json:"accuracies"`
	Kappas     []float64 `json:"kappas"`
	Commit     []string  `json:"commit"`
	BeliefStay float64   `json:"beliefStay"`
}

// LoadConfig parses the embedded configs.json.
func LoadConfig() (*Config, error) {
	var c Config
	if err := json.Unmarshal(configsJSON, &c); err != nil {
		return nil, fmt.Errorf("configs.json: %w", err)
	}
	return &c, nil
}

// IsDevelopment reports whether seed is a development seed; only those may be run.
func (c *Config) IsDevelopment(seed int) bool {
	for _, s := range c.Seeds.Development {
		if s == seed {
			return true
		}
	}
	return false
}
