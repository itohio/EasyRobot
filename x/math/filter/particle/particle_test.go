package particle

// Tests written from SPEC.md before any implementation (ER-PARTICLE-RED-1). One test per SPEC item, named after its number;
// every threshold, N, seed and map is SPEC.md's. They run against the stub API and must fail there.
//
// The 1-D world of SPEC.md items 10 to 12: passable point features along a corridor; a forward ToF reads the distance to the
// next feature ahead, capped at 2.0 m; map cells 0.05 m; the robot drives at 0.25 m/s with 3 percent slip noise and bounces at
// 0.1 m and 9.9 m; odometry noise 0.01 m/s; ToF noise 0.049 m; 30 Hz. The filter's generator is rand.New(rand.NewPCG(seed, 0)),
// the simulator's rand.New(rand.NewPCG(1000+seed, 0)), seeds 0 to 99.

import (
	"math"
	"slices"
	"testing"

	"math/rand/v2"

	"github.com/itohio/EasyRobot/x/math/filter"
)

const (
	corridorLen = 10.0
	cell        = 0.05 // map cell, metres
	maxRange    = 2.0
	tofNoise    = 0.049
	hz          = 30.0
	speed       = 0.25
	seeds       = 100
)

var (
	mapA = []float32{2.0, 5.5, 8.0, 10.0}                                    // item 10
	mapB = []float32{2.0, 7.0, 8.0, 10.0}                                    // item 11
	mapC = []float32{0.6, 1.9, 2.7, 3.8, 4.5, 5.9, 6.8, 7.8, 8.4, 9.4, 10.0} // item 12: about one feature per metre
)

type world struct {
	feat     []float32
	rangeMap [201]float32 // expected range ahead from cell i
}

func newWorld(feat []float32) *world {
	w := &world{feat: feat}
	for i := range w.rangeMap {
		w.rangeMap[i] = w.trueRange(float32(i) * cell)
	}
	return w
}

func (w *world) trueRange(x float32) float32 {
	for _, o := range w.feat {
		if o >= x {
			return min(o-x, maxRange)
		}
	}
	return maxRange
}

func (w *world) expect(s *float32) float32 { return w.rangeMap[int(*s*(1/cell)+0.5)] }

func clamp(x float32) float32 { return max(0, min(corridorLen, x)) }

type motion1D struct{}

func (motion1D) Move(dst, src *float32, u, dt float32, r *rand.Rand) {
	*dst = clamp(*src + u*dt + MotionSigma1D*float32(r.NormFloat64()))
}

// userSensor is the user-written Sensor equal to WeightBell with the default Sigma and Floor.
type userSensor struct{ w *world }

func (s userSensor) Weight(x *float32, z float32) float32 {
	d := z - s.w.expect(x)
	u := d * d / (2 * SigmaToF * SigmaToF)
	return SensorFloor + 1/((1+u)*(1+u))
}

func weightedMean(out *float32, ps []float32, w []float32) {
	var m float32
	for i := range ps {
		m += ps[i] * w[i]
	}
	*out = m
}

func initUniform(s *float32, r *rand.Rand) { *s = r.Float32() * corridorLen }

// filterCfg is the configuration of the 1-D examples: Bell weight, default Sigma and Floor, recovery off unless a pair is given.
func filterCfg(w *world, seed uint64, n int, slow, fast float32) Config[float32] {
	return Config[float32]{
		N: n, Rand: rand.New(rand.NewPCG(seed, 0)), Init: initUniform, Mean: weightedMean,
		AlphaSlow: slow, AlphaFast: fast, Weight: WeightBell, Expect: w.expect,
	}
}

func newFilter1D(w *world, seed uint64, n int, slow, fast float32) *Filter[float32, float32, float32] {
	return New[float32, float32, float32](filterCfg(w, seed, n, slow, fast), motion1D{}, nil)
}

type sim struct {
	w    *world
	x, v float32
	r    *rand.Rand
}

func newSim(w *world, seed int, x, v float32) *sim {
	return &sim{w: w, x: x, v: v, r: rand.New(rand.NewPCG(uint64(1000+seed), 0))}
}

// step advances the robot one 30 Hz tick and returns the odometry speed and the ToF reading.
func (s *sim) step() (u, z float32) {
	dt := float32(1 / hz)
	s.x = clamp(s.x + s.v*dt*(1+0.03*float32(s.r.NormFloat64())))
	u = s.v + 0.01*float32(s.r.NormFloat64())
	z = s.w.trueRange(s.x) + tofNoise*float32(s.r.NormFloat64())
	if s.x >= 9.9 {
		s.v = -speed
	}
	if s.x <= 0.1 {
		s.v = speed
	}
	return
}

func in1D(u, z float32) Input[float32, float32] {
	return Input[float32, float32]{Control: u, Meas: z, HasMeas: true}
}

func pct(xs []float64, p float64) float64 {
	if len(xs) == 0 {
		return math.Inf(1)
	}
	s := slices.Clone(xs)
	slices.Sort(s)
	return s[int(p*float64(len(s)-1)+0.5)]
}

// near is the weight within 0.3 m of x.
func near(f *Filter[float32, float32, float32], x float32) float64 {
	var w float64
	ps, ws := f.Particles(), f.Weights()
	for i := range ps {
		if math.Abs(float64(ps[i]-x)) < 0.3 {
			w += float64(ws[i])
		}
	}
	return w
}

// SPEC item 10: 1-D tracking, map A, N = ParticlesCorridor1D, recovery off, error from 10 s to 30 s pooled over 100 seeds.
func TestSpec10_Tracking(t *testing.T) {
	w := newWorld(mapA)
	var errs []float64
	for seed := 0; seed < seeds; seed++ {
		f := newFilter1D(w, uint64(seed), ParticlesCorridor1D, 0, 0)
		s := newSim(w, seed, 0.3, speed)
		for i := 0; i < 900; i++ {
			u, z := s.step()
			f.Update(1/hz, in1D(u, z))
			if i >= 300 {
				errs = append(errs, math.Abs(float64(f.Output().Mean-s.x)))
			}
		}
	}
	med, p95 := pct(errs, .5), pct(errs, .95)
	t.Logf("tracking N=%d: %d errors, median %.4f m, p95 %.4f m", ParticlesCorridor1D, len(errs), med, p95)
	if len(errs) != seeds*600 {
		t.Fatalf("pooled %d errors, want %d", len(errs), seeds*600)
	}
	if !(med <= 0.02) {
		t.Errorf("median error %.4f m > 0.02 m", med)
	}
	if !(p95 <= 0.10) {
		t.Errorf("p95 error %.4f m > 0.10 m", p95)
	}
}

// SPEC item 11: ambiguity on map B, N = 500, recovery off.
func TestSpec11_Ambiguity(t *testing.T) {
	w := newWorld(mapB)
	bimodal, collapsed := 0, 0
	for seed := 0; seed < seeds; seed++ {
		f := newFilter1D(w, uint64(seed), 500, 0, 0)
		s := newSim(w, seed, 1.0, 0)
		for i := 0; i < 90; i++ { // 3 s standing still
			u, z := s.step()
			f.Update(1/hz, in1D(u, z))
		}
		truth := near(f, 1.0)
		alias := near(f, 6.0) + near(f, 7.0) + near(f, 9.0)
		if truth > 0.10 && truth < 0.90 && alias > 0.10 {
			bimodal++
		}
		s.v = speed
		for i := 0; i < 450; i++ { // 15 s of driving, to 4.75 m
			u, z := s.step()
			f.Update(1/hz, in1D(u, z))
		}
		if near(f, s.x) >= 0.90 {
			collapsed++
		}
	}
	t.Logf("ambiguity: bimodal after 3 s %d/%d, collapsed after 15 s %d/%d", bimodal, seeds, collapsed, seeds)
	if bimodal < 80 {
		t.Errorf("bimodal after 3 s in %d of %d seeds, want >= 80", bimodal, seeds)
	}
	if collapsed < 90 {
		t.Errorf("collapsed onto the truth in %d of %d seeds, want >= 90", collapsed, seeds)
	}
}

// kidnap runs map C with the robot moved 3 m at 30 s and returns the recovery time in seconds per seed (+Inf when not
// recovered within 30 s). Recovery = 30 consecutive updates with |Mean - truth| < 0.15 m.
func kidnap(slow, fast float32) []float64 {
	w := newWorld(mapC)
	times := make([]float64, seeds)
	for seed := 0; seed < seeds; seed++ {
		f := newFilter1D(w, uint64(seed), ParticlesCorridor1D, slow, fast)
		s := newSim(w, seed, 0.3, speed)
		times[seed] = math.Inf(1)
		ok := 0
		for i := 0; i < 1800; i++ {
			if i == 900 {
				if s.x < 5 {
					s.x += 3
				} else {
					s.x -= 3
				}
			}
			u, z := s.step()
			f.Update(1/hz, in1D(u, z))
			if i >= 900 {
				if math.Abs(float64(f.Output().Mean-s.x)) < 0.15 {
					if ok++; ok >= 30 && math.IsInf(times[seed], 1) {
						times[seed] = float64(i-29-900) / hz
					}
				} else {
					ok = 0
				}
			}
		}
	}
	return times
}

// SPEC item 12: kidnapped on the feature-dense map C, N = 500.
func TestSpec12_Kidnapped(t *testing.T) {
	count := func(ts []float64) int {
		n := 0
		for _, x := range ts {
			if !math.IsInf(x, 1) {
				n++
			}
		}
		return n
	}
	on := kidnap(RecoverySlow, RecoveryFast)
	off := kidnap(0, 0)
	t.Logf("recovery on: %d/%d within 30 s, median %.1f s; off: %d/%d, median %.1f s", count(on), seeds, pct(on, .5), count(off), seeds, pct(off, .5))
	if m := pct(on, .5); !(m <= 12) {
		t.Errorf("recovery on: median %.1f s > 12 s", m)
	}
	if c := count(on); c < 80 {
		t.Errorf("recovery on: %d of %d seeds recovered within 30 s, want >= 80", c, seeds)
	}
	if m := pct(off, .5); !(m >= 15) {
		t.Errorf("recovery off: median %.1f s < 15 s", m)
	}
}

// fixture2 builds the 2-particle fixture of item 13: particle i holds the reading its sensor should give (1.00 m and 1.07 m).
func fixture2(model WeightModel, user Sensor[float32, float32], expect func(*float32) float32, n int) *Filter[float32, float32, float32] {
	vals := []float32{1.00, 1.07}
	i := 0
	return New[float32, float32, float32](Config[float32]{
		N: n, Rand: rand.New(rand.NewPCG(1, 2)),
		Init:       func(s *float32, r *rand.Rand) { *s = vals[i%len(vals)]; i++ },
		ResampleAt: 0.01, Weight: model, Expect: expect, Sigma: 0.07, Floor: 0.02,
	}, motion1D{}, user)
}

func mustPanic(t *testing.T, name string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s: no panic", name)
		}
	}()
	fn()
}

type constSensor struct{ v float32 }

func (c constSensor) Weight(*float32, float32) float32 { return c.v }

// SPEC item 13: each built-in model is selected through Config and gives its own known result.
func TestSpec13_WeightModels(t *testing.T) {
	expect := func(s *float32) float32 { return *s }
	d := float64(float32(1.07) - float32(1.00))
	u := d * d / (2 * 0.07 * 0.07)
	rawBell := [2]float64{0.02 + 1, 0.02 + 1/((1+u)*(1+u))}
	rawGauss := [2]float64{0.02 + 1, 0.02 + math.Exp(-u)}
	// SPEC.md's rounded raw values.
	if math.Abs(rawBell[1]-0.464444) > 1e-5 || math.Abs(rawGauss[1]-0.626531) > 1e-5 {
		t.Fatalf("fixture raw weights %v %v differ from SPEC's 0.464444 and 0.626531", rawBell[1], rawGauss[1])
	}
	check := func(name string, model WeightModel, raw [2]float64) []float32 {
		f := fixture2(model, nil, expect, 2)
		f.Correct(1.00)
		got := f.Weights()
		if len(got) != 2 {
			t.Errorf("%s: %d weights, want 2", name, len(got))
			return nil
		}
		sum := raw[0] + raw[1]
		for i := range raw {
			if want := raw[i] / sum; math.Abs(float64(got[i])-want) > 1e-6 {
				t.Errorf("%s: weight %d = %.7f, want %.7f", name, i, got[i], want)
			}
		}
		return got
	}
	bell := check("WeightBell", WeightBell, rawBell)
	gauss := check("WeightGaussian", WeightGaussian, rawGauss)
	if bell != nil && gauss != nil && bell[1] == gauss[1] {
		t.Errorf("the two models gave the same weight %.7f", bell[1])
	}
	// WeightUser with a constant sensor leaves the weights at 1/N.
	f := fixture2(WeightUser, constSensor{3}, nil, 8)
	f.Correct(1.00)
	ws := f.Weights()
	if len(ws) != 8 {
		t.Errorf("WeightUser: %d weights, want 8", len(ws))
	}
	for i, x := range ws {
		if math.Abs(float64(x)-1.0/8) > 1e-6 {
			t.Errorf("WeightUser: weight %d = %v, want 1/8", i, x)
		}
	}
	// Misconfigurations of item 2.
	mustPanic(t, "built-in model without Expect", func() { fixture2(WeightBell, nil, nil, 2) })
	mustPanic(t, "built-in model with a Sensor", func() { fixture2(WeightGaussian, constSensor{1}, expect, 2) })
	mustPanic(t, "built-in model with Z != float32", func() {
		New[float32, float32, int](Config[float32]{N: 2, Rand: rand.New(rand.NewPCG(1, 2)), Init: initUniform, Weight: WeightBell, Expect: expect}, motion1D{}, nil)
	})
	mustPanic(t, "WeightUser without a Sensor", func() { fixture2(WeightUser, nil, nil, 2) })
}

// SPEC item 14: the interface, and every Config panic of item 5.
func TestSpec14_Interface(t *testing.T) {
	var _ filter.Filter[Input[float32, float32], Estimate[float32]] = (*Filter[float32, float32, float32])(nil)
	w := newWorld(mapA)
	base := func() Config[float32] { return filterCfg(w, 1, 100, 0, 0) }
	bad := map[string]func(*Config[float32]){
		"N < 2":              func(c *Config[float32]) { c.N = 1 },
		"nil Rand":           func(c *Config[float32]) { c.Rand = nil },
		"nil Init":           func(c *Config[float32]) { c.Init = nil },
		"ResampleAt > 1":     func(c *Config[float32]) { c.ResampleAt = 1.5 },
		"ResampleAt < 0":     func(c *Config[float32]) { c.ResampleAt = -0.1 },
		"only AlphaSlow set": func(c *Config[float32]) { c.AlphaSlow, c.AlphaFast = 0.01, 0 },
		"only AlphaFast set": func(c *Config[float32]) { c.AlphaSlow, c.AlphaFast = 0, 0.3 },
		"AlphaSlow >= Fast":  func(c *Config[float32]) { c.AlphaSlow, c.AlphaFast = 0.3, 0.3 },
		"AlphaFast > 1":      func(c *Config[float32]) { c.AlphaSlow, c.AlphaFast = 0.01, 1.5 },
		"negative AlphaSlow": func(c *Config[float32]) { c.AlphaSlow, c.AlphaFast = -0.01, 0.3 },
		"negative Sigma":     func(c *Config[float32]) { c.Sigma = -1 },
		"negative Floor":     func(c *Config[float32]) { c.Floor = -1 },
	}
	for name, mod := range bad {
		cfg := base()
		mod(&cfg)
		mustPanic(t, name, func() { New[float32, float32, float32](cfg, motion1D{}, nil) })
	}
	// A valid configuration must not panic.
	func() {
		defer func() {
			if r := recover(); r != nil {
				t.Errorf("valid config panicked: %v", r)
			}
		}()
		New[float32, float32, float32](base(), motion1D{}, nil)
	}()
}

// countSource counts the 64-bit draws a rand.Rand takes: one rand.Float32 is one draw.
type countSource struct {
	src rand.Source
	n   int
}

func (c *countSource) Uint64() uint64 { c.n++; return c.src.Uint64() }

// weightsForESS returns four raw weights (a, b, b, b) summing to 1 whose effective sample size 1/sum(w^2) is ess.
func weightsForESS(ess float64) [4]float32 {
	// a + 3b = 1 and a^2 + 3b^2 = 1/ess  =>  12 b^2 - 6 b + 1 - 1/ess = 0, the smaller root.
	b := (6 - math.Sqrt(36-48*(1-1/ess))) / 24
	return [4]float32{float32(1 - 3*b), float32(b), float32(b), float32(b)}
}

// rawSensor scores a particle with the raw weight it holds.
type rawSensor struct{}

func (rawSensor) Weight(s *float32, _ float32) float32 { return *s }

type noMotion struct{}

func (noMotion) Move(dst, src *float32, _, _ float32, _ *rand.Rand) { *dst = *src }

func fixture4(raw [4]float32, cs *countSource) *Filter[float32, float32, float32] {
	i := 0
	return New[float32, float32, float32](Config[float32]{
		N: 4, Rand: rand.New(cs), ResampleAt: 0.5,
		Init: func(s *float32, r *rand.Rand) { *s = raw[i%4]; i++ },
	}, noMotion{}, rawSensor{})
}

// SPEC item 9: systematic resampling, one Float32 draw, only when ESS < ResampleAt x N; weights 1/N after.
func TestSpec09_ResamplingRule(t *testing.T) {
	// ESS 3.2 >= 0.5 x 4: no resampling, no random draw, particles unchanged.
	raw := weightsForESS(3.2)
	cs := &countSource{src: rand.NewPCG(1, 2)}
	f := fixture4(raw, cs)
	before := cs.n
	f.Correct(0)
	if cs.n != before {
		t.Errorf("ESS 3.2: %d random draws, want 0", cs.n-before)
	}
	if f.Output().Resampled {
		t.Errorf("ESS 3.2: Resampled is true")
	}
	if ps := f.Particles(); len(ps) != 4 || ps[0] != raw[0] || ps[1] != raw[1] {
		t.Errorf("ESS 3.2: particles changed: %v", ps)
	}
	ws := f.Weights()
	if len(ws) == 4 {
		var sum, sq float64
		for _, x := range ws {
			sum += float64(x)
			sq += float64(x) * float64(x)
		}
		if math.Abs(sum-1) > 1e-4 || math.Abs(1/sq-3.2) > 1e-3 {
			t.Errorf("ESS 3.2: weights sum %.5f, ESS %.4f", sum, 1/sq)
		}
	} else {
		t.Errorf("ESS 3.2: %d weights, want 4", len(ws))
	}
	// ESS 1.2 < 2: one resample, one random draw, weights 1/N, every particle a copy of an original.
	raw = weightsForESS(1.2)
	cs = &countSource{src: rand.NewPCG(1, 2)}
	f = fixture4(raw, cs)
	before = cs.n
	f.Correct(0)
	if cs.n-before != 1 {
		t.Errorf("ESS 1.2: %d random draws, want 1", cs.n-before)
	}
	if !f.Output().Resampled {
		t.Errorf("ESS 1.2: Resampled is false")
	}
	if ws := f.Weights(); len(ws) == 4 {
		for i, x := range ws {
			if math.Abs(float64(x)-0.25) > 1e-6 {
				t.Errorf("ESS 1.2: weight %d = %v after resampling, want 0.25", i, x)
			}
		}
	} else {
		t.Errorf("ESS 1.2: %d weights, want 4", len(ws))
	}
	for i, p := range f.Particles() {
		if !slices.Contains(raw[:], p) {
			t.Errorf("ESS 1.2: particle %d = %v is not one of the originals %v", i, p, raw)
		}
	}
	// An impossible reading: every weight zero. Finite state, belief restarted from Init, Injected = N.
	zero := New[float32, float32, float32](Config[float32]{N: 4, Rand: rand.New(rand.NewPCG(1, 2)),
		Init: func(s *float32, r *rand.Rand) { *s = r.Float32() }}, noMotion{}, constSensor{0})
	zero.Correct(1e30)
	if out := zero.Output(); out.Injected != 4 {
		t.Errorf("impossible reading: Injected = %d, want 4", out.Injected)
	}
	for i, x := range zero.Weights() {
		if math.Abs(float64(x)-0.25) > 1e-6 {
			t.Errorf("impossible reading: weight %d = %v, want 0.25", i, x)
		}
	}
	if len(zero.Particles()) != 4 {
		t.Errorf("impossible reading: %d particles, want 4", len(zero.Particles()))
	}
	// Reset restores the initial belief.
	f = newFilter1D(newWorld(mapA), 1, 100, 0, 0)
	f.Reset()
	if ws := f.Weights(); len(ws) != 100 || math.Abs(float64(ws[0])-0.01) > 1e-6 {
		t.Errorf("after Reset: %d weights, first %v, want 100 and 0.01", len(ws), ws)
	}
	// A state holding a slice survives resampling with Copy: no aliasing, contents intact, Copy called.
	copies := 0
	j := 0
	g := New[blob, float32, float32](Config[blob]{
		N: 4, Rand: rand.New(rand.NewPCG(1, 2)), ResampleAt: 0.5,
		Init: func(s *blob, r *rand.Rand) { s.id = raw[j%4]; s.data = []float32{raw[j%4], 7}; j++ },
		Copy: func(dst, src *blob) { copies++; dst.id = src.id; dst.data = append(dst.data[:0], src.data...) },
	}, blobMotion{}, blobSensor{})
	g.Correct(0)
	if copies == 0 {
		t.Errorf("Copy was never called by a resample")
	}
	ps := g.Particles()
	for i := range ps {
		if len(ps[i].data) != 2 || ps[i].data[0] != ps[i].id || ps[i].data[1] != 7 {
			t.Errorf("particle %d: data %v does not match id %v", i, ps[i].data, ps[i].id)
		}
		for k := i + 1; k < len(ps); k++ {
			if &ps[i].data[0] == &ps[k].data[0] {
				t.Errorf("particles %d and %d share a backing array", i, k)
			}
		}
	}
}

// blob is a state holding a slice (the FastSLAM shape).
type blob struct {
	id   float32
	data []float32
}

type blobMotion struct{}

func (blobMotion) Move(dst, src *blob, _, _ float32, _ *rand.Rand) {}

type blobSensor struct{}

func (blobSensor) Weight(s *blob, _ float32) float32 { return s.id }

// SPEC item 8: two filters with the same seed give bit-identical outputs; Reset plus a re-seeded generator replays them.
func TestSpec08_Determinism(t *testing.T) {
	w := newWorld(mapA)
	mk := func() (*Filter[float32, float32, float32], *rand.PCG) {
		pcg := rand.NewPCG(1, 2)
		cfg := filterCfg(w, 0, 500, RecoverySlow, RecoveryFast)
		cfg.Rand = rand.New(pcg)
		return New[float32, float32, float32](cfg, motion1D{}, nil), pcg
	}
	type trace struct {
		mean, ess []uint32
		inj       []int
		ps, ws    []uint32
	}
	run := func(f *Filter[float32, float32, float32]) trace {
		var tr trace
		s := newSim(w, 7, 0.3, speed)
		for i := 0; i < 1000; i++ {
			u, z := s.step()
			f.Update(1/hz, in1D(u, z))
			o := f.Output()
			tr.mean = append(tr.mean, math.Float32bits(o.Mean))
			tr.ess = append(tr.ess, math.Float32bits(o.ESS))
			tr.inj = append(tr.inj, o.Injected)
		}
		for _, p := range f.Particles() {
			tr.ps = append(tr.ps, math.Float32bits(p))
		}
		for _, x := range f.Weights() {
			tr.ws = append(tr.ws, math.Float32bits(x))
		}
		return tr
	}
	f1, p1 := mk()
	f2, _ := mk()
	a, b := run(f1), run(f2)
	if len(a.ps) != 500 || len(a.ws) != 500 {
		t.Fatalf("%d particles and %d weights, want 500 each", len(a.ps), len(a.ws))
	}
	same := func(name string, x, y trace) {
		if !slices.Equal(x.mean, y.mean) || !slices.Equal(x.ess, y.ess) || !slices.Equal(x.inj, y.inj) || !slices.Equal(x.ps, y.ps) || !slices.Equal(x.ws, y.ws) {
			t.Errorf("%s: outputs differ", name)
		}
	}
	same("two filters, same seed", a, b)
	p1.Seed(1, 2) // the reseed first, so that Reset's Init draws come from the reseeded stream
	f1.Reset()
	same("after re-seed and Reset", a, run(f1))
	// A different seed must differ (the test is not vacuous).
	cfg := filterCfg(w, 0, 500, RecoverySlow, RecoveryFast)
	cfg.Rand = rand.New(rand.NewPCG(3, 4))
	if c := run(New[float32, float32, float32](cfg, motion1D{}, nil)); slices.Equal(a.ps, c.ps) {
		t.Errorf("a different seed gave identical particles")
	}
	var sum float64
	for _, x := range f1.Weights() {
		sum += float64(x)
	}
	if math.Abs(sum-1) > 1e-4 {
		t.Errorf("weights sum to %.6f, want 1 within 1e-4", sum)
	}
}

// SPEC item 7: no allocation after New in Update, Predict and Correct, for every weight model, with recovery on, in a window that
// contains resamples, every one of them obeying the ESS rule.
func TestSpec07_NoAllocation(t *testing.T) {
	w := newWorld(mapA)
	models := map[string]func(seed uint64) *Filter[float32, float32, float32]{
		"user": func(seed uint64) *Filter[float32, float32, float32] {
			cfg := filterCfg(w, seed, 500, RecoverySlow, RecoveryFast)
			cfg.Weight, cfg.Expect = WeightUser, nil
			return New[float32, float32, float32](cfg, motion1D{}, userSensor{w})
		},
		"bell": func(seed uint64) *Filter[float32, float32, float32] {
			return newFilter1D(w, seed, 500, RecoverySlow, RecoveryFast)
		},
		"gaussian": func(seed uint64) *Filter[float32, float32, float32] {
			cfg := filterCfg(w, seed, 500, RecoverySlow, RecoveryFast)
			cfg.Weight = WeightGaussian
			return New[float32, float32, float32](cfg, motion1D{}, nil)
		},
	}
	for name, mk := range models {
		f := mk(1)
		s := newSim(w, 1, 0.3, speed)
		for i := 0; i < 600; i++ { // converge
			u, z := s.step()
			f.Update(1/hz, in1D(u, z))
		}
		if s.x < 5 { // kidnap, so that the measured runs inject
			s.x += 3
		} else {
			s.x -= 3
		}
		resampled, wrongRule, runs := 0, 0, 0
		a := testing.AllocsPerRun(1000, func() {
			u, z := s.step()
			f.Update(1/hz, in1D(u, z))
			o := f.Output()
			runs++
			if o.Resampled {
				resampled++
			}
			if o.Resampled != (o.ESS < ResampleESS*500) { // item 9: resample exactly when ESS < ResampleAt x N
				wrongRule++
			}
		})
		if a != 0 {
			t.Errorf("%s: Update allocates %v times per call", name, a)
		}
		if resampled == 0 {
			t.Errorf("%s: none of the %d measured updates resampled: the zero would not cover the resample path", name, runs)
		}
		if wrongRule != 0 {
			t.Errorf("%s: %d of %d measured updates resampled against the ESS rule (Resampled must equal ESS < ResampleESS x N)", name, wrongRule, runs)
		}
		if a := testing.AllocsPerRun(1000, func() { f.Predict(speed, 1/hz) }); a != 0 {
			t.Errorf("%s: Predict allocates %v times per call", name, a)
		}
		u, z := s.step()
		_ = u
		if a := testing.AllocsPerRun(1000, func() { f.Correct(z) }); a != 0 {
			t.Errorf("%s: Correct allocates %v times per call", name, a)
		}
		if len(f.Particles()) != 500 {
			t.Errorf("%s: %d particles, want 500", name, len(f.Particles()))
		}
	}
}
