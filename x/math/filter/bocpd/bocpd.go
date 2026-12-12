// Package bocpd is a Bayesian online changepoint filter (Adams and MacKay 2007): a float32 filter that follows the level of
// a noisy signal like an exponential moving average whose memory is chosen by probability. See SPEC.md.
//
// The filter keeps K hypotheses ("the last change was n samples ago"), each with a Normal-Gamma belief about the level and
// the noise since that change, and the probability of each. A sample moves probability to the hypotheses that predicted it
// well; at every sample each hypothesis has the chance Hazard of being replaced by "a change just happened". The output is
// the probability-weighted mean: a long average while the signal is calm, a short one right after a step.
//
// Everything is allocated in New; Process and Update allocate nothing.
package bocpd

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/filter"
)

// Prior is the Normal-Gamma belief the first run starts from; runs born from a later change share Alpha and Beta, start at the
// level the filter was reporting and use Config.KappaNew.
type Prior struct {
	Mu    float32 // level the FIRST run starts at (runs born from a later change start at the level the filter was reporting); learned, as the mean of the learning window, when Beta is 0
	Kappa float32 // samples' worth of belief in Mu for the FIRST run (the one that starts at New, Reset or the end of the learning window); > 0. Runs born from a later change use Config.KappaNew
	Alpha float32 // with Beta, the belief about the noise: sigma^2 is about Beta/Alpha; > 0
	Beta  float32 // 0 = learn from the first LearnN samples; > 0 = used as given, in the signal's unit squared times Alpha
}

// Config is the filter's configuration; see SPEC.md for the meaning and constants.go for the predefined values.
type Config struct {
	// Hazard is the chance of a change at any one sample, 1/expected run length, in (0,1).
	// A LARGER hazard believes a change sooner: it detects faster and false-alarms more.
	// A SMALLER hazard trusts long calm runs: it is slower to believe a change and false-alarms less.
	Hazard float32
	Prior  Prior
	K      int // run lengths kept (cost and memory are linear in K); >= 2
	Recent int // m: PRecent is P(change within the last m samples); >= 1
	// LearnN is the number of samples used to learn Beta when Prior.Beta is 0; >= 8. The window is calibration only: its
	// samples are not filtered, and a change inside it biases the learned noise up.
	LearnN int
	// KappaNew is the samples' worth of belief in its starting level (the Mean the filter was reporting) that a run born from a
	// change starts with; 0 = KappaNewDefault (0.01), and it is never larger than Prior.Kappa. After a step of size D such a
	// run is off by about KappaNew D / (KappaNew + n) at n samples, so it is small. Smaller settles cleaner after a big step
	// and detects small steps later; larger the other way: KappaNewBalanced (0.03) and KappaNewSensitive (0.1) are the
	// measured alternatives, and constants.go gives what each costs.
	KappaNew float32
}

// Estimate is everything one sample gives.
type Estimate struct {
	Mean      float32 // posterior-weighted mean (what Process returns)
	PRecent   float32 // P(run length <= Recent), in [0,1]: a pulse about Recent samples wide after a change, not a latch; 0 for the first Recent samples after a start (see Filter)
	RunLength int     // most probable run length: samples since the last change
}

// slot is one run: n samples seen (n < 0: the slot is unused), the Normal-Gamma statistics and the run's probability w.
// kappa = k0 + n and alpha follow from n; c is lnGamma(alpha+1/2) - lnGamma(alpha), kept by the step c' = ln(alpha) - c.
type slot struct {
	n    int32
	k0   float32 // the run's Kappa before any sample: Prior.Kappa for the first run, the new-run Kappa for the others
	mu   float32
	beta float32
	c    float32
	w    float32
}

// Filter is a Bayesian online changepoint filter. Not safe for concurrent use.
//
// Start-up rule: right after a start every run is younger than Recent, so P(run length <= Recent) would read 1 although
// no change happened. The filter therefore reports PRecent = 0 for the first Recent samples it filters after New, Reset or
// the end of the learning window (Mean and RunLength are not affected), and the probability as it is from then on. A
// change that makes every run impossible (an outlier beyond float32) is reported, with PRecent = 1, at any time.
type Filter struct {
	cfg   Config
	prior Prior   // the prior in use: cfg.Prior with Mu and Beta filled in once learned
	kNew  float32 // Kappa of runs born from a change: min(KappaNew or KappaNewDefault, prior.Kappa)
	age   int     // samples filtered since the start (New, Reset or the end of the learning window)
	c0    float32
	s     []slot
	in    float32
	out   Estimate

	learning       bool
	seen           int
	sum, last, sd2 float32 // the learning window: sum, last sample, sum of squared successive differences
}

var (
	_ filter.Processor[float32]        = (*Filter)(nil)
	_ filter.Filter[float32, Estimate] = (*Filter)(nil)
)

const (
	ln2pi  = 1.8378770664093453
	maxRun = 1 << 24 // n is a float32 count: beyond 2^24 an increment is lost
	minVar = 1e-12   // the noise learned from a constant window, relative to 1 + mean^2
)

// New returns a filter; it panics on a bad config.
func New(cfg Config) *Filter {
	p := cfg.Prior
	if !(cfg.Hazard > 0 && cfg.Hazard < 1) || cfg.K < 2 || cfg.Recent < 1 ||
		!(p.Kappa > 0) || !(p.Alpha > 0) || !(p.Beta >= 0) || (p.Beta == 0 && cfg.LearnN < 8) || !(cfg.KappaNew >= 0) {
		panic("bocpd: bad config")
	}
	f := &Filter{cfg: cfg, s: make([]slot, cfg.K)}
	f.kNew = cfg.KappaNew
	if f.kNew == 0 {
		f.kNew = KappaNewDefault
	}
	f.kNew = min(f.kNew, p.Kappa)
	f.Reset()
	return f
}

// DefaultConfig is HazardSensor, a learned Beta (so a learned Mu), Kappa 1 for the first run and KappaNewDefault (0.01) for the
// runs born from a change, DefaultK, RecentDefault and LearnSamples.
func DefaultConfig() Config {
	return Config{Hazard: HazardSensor, Prior: Prior{Kappa: 1, Alpha: 1}, K: DefaultK, Recent: RecentDefault, LearnN: LearnSamples}
}

// Reset returns the filter to the state New gives; learning starts again if Prior.Beta was 0.
func (f *Filter) Reset() {
	f.in = 0
	f.prior = f.cfg.Prior
	f.out = Estimate{Mean: f.prior.Mu}
	f.seen, f.sum, f.last, f.sd2 = 0, 0, 0, 0
	f.learning = f.prior.Beta == 0
	if !f.learning {
		f.start()
	}
}

// start makes the prior's constant and one fresh run of weight 1.
func (f *Filter) start() {
	f.c0 = lgamma(f.prior.Alpha+0.5) - lgamma(f.prior.Alpha)
	f.age = 0
	f.clear()
}

func (f *Filter) clear() {
	for i := range f.s {
		f.s[i] = slot{n: -1}
	}
	f.fresh(0, 1, f.prior.Mu, f.prior.Kappa)
}

func lgamma(x float32) float32 { l, _ := math32.Lgamma(x); return l }

func (f *Filter) fresh(i int, w, mu, k0 float32) {
	f.s[i] = slot{n: 0, k0: k0, mu: mu, beta: f.prior.Beta, c: f.c0, w: w}
}

// Process feeds x and returns the posterior-weighted mean (filter.Processor).
func (f *Filter) Process(x float32) float32 {
	f.Update(0, x)
	return f.out.Mean
}

// Update feeds x; timestep is ignored, the hazard is per sample (filter.Updater).
// A NaN or infinite x is ignored: the state is unchanged and Input returns it as given.
func (f *Filter) Update(timestep, x float32) {
	f.in = x
	if math32.IsNaN(x) || math32.IsInf(x, 0) {
		return
	}
	if f.learning {
		f.learn(x)
		return
	}
	f.step(x)
}

// Input returns the last input as given.
func (f *Filter) Input() float32 { return f.in }

// Output returns the estimate after the last input.
func (f *Filter) Output() Estimate { return f.out }

// Learning reports whether Beta is still being learned from the first LearnN samples.
func (f *Filter) Learning() bool { return f.learning }

// Prior returns the prior in use: the configured one, with Mu and Beta filled in once they have been learned.
func (f *Filter) Prior() Prior { return f.prior }

// learn takes one sample of the calibration window; at LearnN it sets Mu and Beta and starts the first run.
func (f *Filter) learn(x float32) {
	if f.seen > 0 {
		d := x - f.last
		f.sd2 += d * d
	}
	f.last = x
	f.sum += x
	f.seen++
	mean := f.sum / float32(f.seen)
	f.out = Estimate{Mean: mean, RunLength: f.seen}
	if f.seen < f.cfg.LearnN {
		return
	}
	v := 0.5 * f.sd2 / float32(f.seen-1) // von Neumann: half the mean of the N-1 squared successive differences
	if floor := minVar * (1 + mean*mean); !(v > floor) {
		v = floor
	}
	f.prior.Mu, f.prior.Beta = mean, f.prior.Alpha*v
	f.learning = false
	f.start()
	f.out = Estimate{Mean: mean, RunLength: f.seen}
}

// step is one sample of the recursion.
func (f *Filter) step(x float32) {
	h := f.cfg.Hazard
	p := f.prior
	mu0 := f.out.Mean // the level before x: where a run born from a change at this sample starts
	var cp, sum float32
	for i := range f.s {
		q := &f.s[i]
		if q.n < 0 {
			continue
		}
		k := q.k0 + float32(q.n)
		a := p.Alpha + 0.5*float32(q.n)
		d := x - q.mu
		// log of the Student-t predictive density of x under this run
		lp := q.c - 0.5*(ln2pi+math32.Log(q.beta*(k+1)/k)) - (a+0.5)*math32.Log1p(k*d*d/(2*q.beta*(k+1)))
		pr := q.w * math32.Exp(lp)
		cp += pr * h // mass saying "a change happened now"
		q.w = pr * (1 - h)
		sum += pr
		// learn x
		q.beta += k * d * d / (2 * (k + 1))
		q.mu += d / (k + 1)
		q.c = math32.Log(a) - q.c
		if q.n < maxRun {
			q.n++
		}
	}
	if !(sum > 0) || math32.IsInf(sum, 0) {
		// every run found x impossible (an outlier beyond float32): take it as a change
		f.clear()
		f.fresh(0, 1, mu0, f.kNew)
		f.out = Estimate{Mean: mu0, PRecent: 1}
		return
	}
	// the unused or least probable slot makes room for the fresh run
	lo := 0
	for i := range f.s {
		if f.s[i].n < 0 {
			lo = i
			break
		}
		if f.s[i].w < f.s[lo].w {
			lo = i
		}
	}
	f.fresh(lo, cp, mu0, f.kNew)
	// normalise over the runs kept: the pruned run's mass is dropped, so the total is not `sum`
	var total float32
	for i := range f.s {
		if f.s[i].n >= 0 {
			total += f.s[i].w
		}
	}
	inv := 1 / total
	var mean, recent, best float32
	rl := 0
	for i := range f.s {
		q := &f.s[i]
		if q.n < 0 {
			continue
		}
		q.w *= inv
		mean += q.w * q.mu
		if int(q.n) <= f.cfg.Recent {
			recent += q.w
		}
		if q.w > best || (q.w == best && int(q.n) < rl) {
			best, rl = q.w, int(q.n)
		}
	}
	if f.age < f.cfg.Recent {
		f.age++
		recent = 0
	}
	f.out = Estimate{Mean: mean, PRecent: recent, RunLength: rl}
}
