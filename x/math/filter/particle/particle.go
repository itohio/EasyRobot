// Package particle is a generic Monte Carlo localisation filter (SPEC.md): N weighted guesses of a state S, moved by the control
// plus noise, scored against each measurement, and resampled (systematic resampling) when too few still matter. The user supplies
// the state type, the motion model and either a Sensor or one of the built-in weight models; the random numbers come from a
// *math/rand/v2.Rand the caller made once at setup. Nothing allocates after New.
package particle

import (
	"math"
	"math/rand/v2"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/filter"
)

// Motion moves ONE particle: dst = src advanced by the control u over dt, plus noise drawn from r. dst and src may alias.
type Motion[S, U any] interface {
	Move(dst, src *S, u U, dt float32, r *rand.Rand)
}

// Sensor says how well a measurement z fits a particle: a likelihood factor >= 0 (not a log), larger = better.
type Sensor[S, Z any] interface {
	Weight(s *S, z Z) float32
}

// WeightModel selects how a particle is scored.
type WeightModel uint8

const (
	// WeightUser uses the Sensor given to New.
	WeightUser WeightModel = iota
	// WeightBell is Floor + 1/(1+u)^2 with u = d*d/(2*Sigma*Sigma): no exp. Pick it on a soft-float chip (the RP2040).
	WeightBell
	// WeightGaussian is Floor + exp(-u): exact. Pick it on the S3, the host and the Pi.
	WeightGaussian
)

// Input is what one Update takes.
type Input[U, Z any] struct {
	Control U
	Meas    Z
	HasMeas bool // false: predict only
}

// Estimate is what one Update gives.
type Estimate[S any] struct {
	Mean      S
	ESS       float32
	Resampled bool
	Injected  int
}

// Config configures New.
type Config[S any] struct {
	N                    int
	Rand                 *rand.Rand
	Init                 func(s *S, r *rand.Rand)
	Copy                 func(dst, src *S)
	Mean                 func(out *S, ps []S, w []float32)
	ResampleAt           float32
	AlphaSlow, AlphaFast float32
	Weight               WeightModel
	Expect               func(s *S) float32
	Sigma                float32
	Floor                float32
}

// Filter is the particle filter. It is not safe for concurrent use; everything it needs is allocated in New.
type Filter[S, U, Z any] struct {
	cfg    Config[S]
	motion Motion[S, U]
	sensor Sensor[S, Z]
	cur    []S // the particles
	nxt    []S // the resampling buffer: swapped with cur, so a resample copies once and allocates nothing
	w      []float32

	inv2s2, floor float32 // built-in models: 1/(2 sigma^2) and the floor
	resampleAt    float32
	recovery      bool

	wSlow, wFast float32 // augmented MCL averages of the mean likelihood
	haveAvg      bool

	in        Input[U, Z]
	mean      S
	dirty     bool // mean is stale
	ess       float32
	resampled bool
	injected  int
}

var _ filter.Filter[Input[float32, float32], Estimate[float32]] = (*Filter[float32, float32, float32])(nil)

// New returns a filter with every particle drawn by cfg.Init and weight 1/N. It panics on a bad configuration (SPEC item 5),
// as bocpd.New does.
func New[S, U, Z any](cfg Config[S], m Motion[S, U], s Sensor[S, Z]) *Filter[S, U, Z] {
	switch {
	case cfg.N < 2:
		panic("particle: N must be >= 2")
	case cfg.Rand == nil:
		panic("particle: Config.Rand is required")
	case cfg.Init == nil:
		panic("particle: Config.Init is required")
	case m == nil:
		panic("particle: a Motion is required")
	case cfg.ResampleAt < 0 || cfg.ResampleAt > 1 || cfg.ResampleAt != cfg.ResampleAt:
		panic("particle: ResampleAt must be in [0, 1]")
	case cfg.Sigma < 0 || cfg.Floor < 0:
		panic("particle: Sigma and Floor must be >= 0")
	}
	recovery := cfg.AlphaSlow != 0 || cfg.AlphaFast != 0
	if recovery && !(cfg.AlphaSlow > 0 && cfg.AlphaSlow < cfg.AlphaFast && cfg.AlphaFast <= 1) {
		panic("particle: recovery needs 0 < AlphaSlow < AlphaFast <= 1, or both 0")
	}
	f := &Filter[S, U, Z]{cfg: cfg, motion: m, sensor: s, recovery: recovery, resampleAt: cfg.ResampleAt}
	switch cfg.Weight {
	case WeightUser:
		if s == nil {
			panic("particle: WeightUser needs a Sensor")
		}
	case WeightBell, WeightGaussian:
		if s != nil || cfg.Expect == nil {
			panic("particle: a built-in weight model needs Expect and no Sensor")
		}
		if _, ok := any(*new(Z)).(float32); !ok {
			panic("particle: a built-in weight model needs Z = float32")
		}
		sigma, floor := cfg.Sigma, cfg.Floor
		if sigma == 0 {
			sigma = SigmaToF
		}
		if floor == 0 {
			floor = SensorFloor
		}
		f.inv2s2, f.floor = 1/(2*sigma*sigma), floor
	default:
		panic("particle: unknown weight model")
	}
	if f.resampleAt == 0 {
		f.resampleAt = ResampleESS
	}
	f.cur, f.nxt, f.w = make([]S, cfg.N), make([]S, cfg.N), make([]float32, cfg.N)
	f.Reset()
	return f
}

// Reset redraws every particle from Init with weight 1/N. The Rand is not reseeded: the caller owns it, and a caller that wants
// the run of a new filter reseeds its generator first and calls Reset after.
func (f *Filter[S, U, Z]) Reset() {
	for i := range f.nxt { // so that a Copy hook finds the same shape in its destination as Init makes
		f.cfg.Init(&f.nxt[i], f.cfg.Rand)
	}
	f.restart()
	f.in = Input[U, Z]{}
	f.haveAvg = false
	f.resampled, f.injected = false, 0
}

// restart draws the whole belief again.
func (f *Filter[S, U, Z]) restart() {
	n := float32(f.cfg.N)
	for i := range f.cur {
		f.cfg.Init(&f.cur[i], f.cfg.Rand)
		f.w[i] = 1 / n
	}
	f.ess = n
	f.dirty = true
}

func (f *Filter[S, U, Z]) cp(dst, src *S) {
	if f.cfg.Copy != nil {
		f.cfg.Copy(dst, src)
		return
	}
	*dst = *src
}

// Update is Predict(in.Control, timestep) and, when in.HasMeas, Correct(in.Meas) (filter.Updater).
func (f *Filter[S, U, Z]) Update(timestep float32, in Input[U, Z]) {
	f.in = in
	f.Predict(in.Control, timestep)
	if in.HasMeas {
		f.Correct(in.Meas)
	}
}

// Predict moves every particle by the control u over dt, with the motion model's noise.
func (f *Filter[S, U, Z]) Predict(u U, dt float32) {
	for i := range f.cur {
		f.motion.Move(&f.cur[i], &f.cur[i], u, dt, f.cfg.Rand)
	}
	f.resampled, f.injected = false, 0
	f.dirty = true
}

// likelihood returns the factor for particle i; a non-finite or negative factor counts as 0.
func (f *Filter[S, U, Z]) likelihood(i int, z Z, zf float32) float32 {
	var l float32
	switch f.cfg.Weight {
	case WeightUser:
		l = f.sensor.Weight(&f.cur[i], z)
	default:
		d := zf - f.cfg.Expect(&f.cur[i])
		u := d * d * f.inv2s2
		if f.cfg.Weight == WeightBell {
			l = f.floor + 1/((1+u)*(1+u))
		} else {
			l = f.floor + math32.Exp(-u)
		}
	}
	if !(l >= 0 && l <= math.MaxFloat32) {
		return 0
	}
	return l
}

// Correct weights every particle by the measurement z and resamples when ESS < ResampleAt x N (systematic resampling, one
// random draw). With recovery on, a fraction of the resampled particles is redrawn from Init.
func (f *Filter[S, U, Z]) Correct(z Z) {
	var zf float32
	if f.cfg.Weight != WeightUser {
		zf = any(z).(float32)
	}
	n := float32(f.cfg.N)
	var sum, avg float32
	for i := range f.cur {
		l := f.likelihood(i, z, zf)
		avg += l
		f.w[i] *= l
		sum += f.w[i]
	}
	f.resampled, f.injected = false, 0
	f.dirty = true
	if !(sum > 0 && sum <= math.MaxFloat32) { // every particle found z impossible: start the belief over
		f.restart()
		f.injected = f.cfg.N
		f.haveAvg = false
		return
	}
	inv := 1 / sum
	var s2 float32
	for i := range f.w {
		f.w[i] *= inv
		s2 += f.w[i] * f.w[i]
	}
	f.ess = 1 / s2
	inj := 0
	if f.recovery {
		avg /= n
		if !f.haveAvg {
			f.wSlow, f.wFast, f.haveAvg = avg, avg, true
		}
		f.wSlow += f.cfg.AlphaSlow * (avg - f.wSlow)
		f.wFast += f.cfg.AlphaFast * (avg - f.wFast)
		if f.wSlow > 0 {
			if p := 1 - f.wFast/f.wSlow; p > 0 {
				inj = int(p * n)
			}
		}
	}
	if f.ess < f.resampleAt*n {
		f.resample(inj)
		f.resampled, f.injected = true, inj
	}
}

// resample is systematic (low-variance) resampling into the second buffer: one random number, N evenly spaced pointers over
// the cumulative weights, one pass. The last inj particles are fresh draws from Init.
func (f *Filter[S, U, Z]) resample(inj int) {
	n := f.cfg.N
	step := 1 / float32(n)
	u := f.cfg.Rand.Float32() * step
	c, i := f.w[0], 0
	for j := 0; j < n-inj; j++ {
		for u > c && i < n-1 {
			i++
			c += f.w[i]
		}
		f.cp(&f.nxt[j], &f.cur[i])
		u += step
	}
	for j := n - inj; j < n; j++ {
		f.cfg.Init(&f.nxt[j], f.cfg.Rand)
	}
	f.cur, f.nxt = f.nxt, f.cur
	for k := range f.w {
		f.w[k] = step
	}
}

// Input returns the last input given to Update.
func (f *Filter[S, U, Z]) Input() Input[U, Z] { return f.in }

// Output returns the estimate: the weighted mean (zero when Config.Mean is nil), the effective sample size, whether the last
// update resampled and how many particles it injected.
func (f *Filter[S, U, Z]) Output() Estimate[S] {
	if f.dirty {
		if f.cfg.Mean != nil {
			f.cfg.Mean(&f.mean, f.cur, f.w)
		}
		f.dirty = false
	}
	return Estimate[S]{Mean: f.mean, ESS: f.ess, Resampled: f.resampled, Injected: f.injected}
}

// Particles returns the particles, read only: a caller that wants more than the mean (the heaviest clump, a histogram, the
// spread) reads them with Weights.
func (f *Filter[S, U, Z]) Particles() []S { return f.cur }

// Weights returns the weights, read only; they sum to 1.
func (f *Filter[S, U, Z]) Weights() []float32 { return f.w }
