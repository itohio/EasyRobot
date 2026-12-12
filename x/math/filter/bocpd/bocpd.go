// Package bocpd is a Bayesian online changepoint filter (Adams and MacKay 2007): a float32 filter that follows the level of
// a noisy signal like an exponential moving average whose memory is chosen by probability. See SPEC.md.
package bocpd

import "github.com/itohio/EasyRobot/x/math/filter"

// Prior is the Normal-Gamma belief a fresh run starts from.
type Prior struct {
	Mu    float32 // level before any data; learned together with Beta when Beta is 0
	Kappa float32 // samples' worth of belief in Mu; > 0
	Alpha float32 // with Beta, the belief about the noise: sigma^2 is about Beta/Alpha; > 0
	Beta  float32 // 0 = learn from the first LearnN samples; > 0 = used as given
}

// Config is the filter's configuration; see SPEC.md for the meaning and the predefined constants.
type Config struct {
	Hazard float32 // chance of a change at any one sample, 1/expected run length; in (0,1)
	Prior  Prior
	K      int // run lengths kept; >= 2
	Recent int // m: PRecent is P(change within the last m samples); >= 1
	LearnN int // samples used to learn Beta when Prior.Beta == 0; >= 8
}

// Estimate is everything one sample gives.
type Estimate struct {
	Mean      float32 // posterior-weighted mean (what Process returns)
	PRecent   float32 // P(run length <= Recent), in [0,1]
	RunLength int     // most probable run length: samples since the last change
}

// slot is one run: n samples seen (n < 0: the slot is unused), the Normal-Gamma statistics and the run's probability w.
type slot struct {
	n    int32
	mu   float32
	beta float32
	c    float32
	w    float32
}

// Filter is a Bayesian online changepoint filter. Not safe for concurrent use.
type Filter struct {
	cfg Config
	s   []slot
	in  float32
	out Estimate
}

var (
	_ filter.Processor[float32]        = (*Filter)(nil)
	_ filter.Filter[float32, Estimate] = (*Filter)(nil)
)

// New returns a filter; it panics on a bad config.
func New(cfg Config) *Filter { return &Filter{cfg: cfg} }

// DefaultConfig is HazardSensor, a learned Beta, DefaultK, RecentDefault and LearnSamples.
func DefaultConfig() Config { return Config{} }

// Reset returns the filter to the state New gives (learning starts again if Beta was 0).
func (f *Filter) Reset() {}

// Process feeds x and returns the posterior-weighted mean (filter.Processor).
func (f *Filter) Process(x float32) float32 { return 0 }

// Update feeds x; timestep is ignored, the hazard is per sample (filter.Updater).
func (f *Filter) Update(timestep, x float32) {}

// Input returns the last input as given.
func (f *Filter) Input() float32 { return 0 }

// Output returns the estimate after the last input.
func (f *Filter) Output() Estimate { return Estimate{} }

// Learning reports whether Beta is still being learned.
func (f *Filter) Learning() bool { return false }

// Prior returns the prior in use, with learned values filled in.
func (f *Filter) Prior() Prior { return Prior{} }
