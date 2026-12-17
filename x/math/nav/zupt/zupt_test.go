package zupt

import (
	"errors"
	"go/ast"
	"go/parser"
	"go/token"
	"math"
	"math/rand/v2"
	"os"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nav/calib"
	"github.com/itohio/EasyRobot/x/math/nav/eskf"
	"github.com/itohio/EasyRobot/x/math/nav/estimator"
	"github.com/itohio/EasyRobot/x/math/nav/estimator/estimatortest"
)

const (
	rate = 100
	dt   = 1.0 / rate
	g    = eskf.StandardGravity
)

// hand is a sensor on a body that is held still (or moved by a given world
// acceleration), badge flat: gravity on the sensor's z. The model is the one
// tufty's motion tests use (app/math1_test.go:75-125): white noise, a
// translational tremor (a damped 8 Hz oscillator), a rotational tremor (a
// real rotation θ' = w - λθ, w an AR(1)), an accelerometer offset and a gyro
// bias.
type hand struct {
	rng        *rand.Rand
	accSD      float64
	gyroSD     float64
	tremA      float64
	tremG      float64
	off, gbias [3]float64
	tg, th     [3]float64
	ox, ov     [3]float64
}

const (
	tremRhoG = 0.92
	tremLam  = 1.0
	oscW0    = 2 * math.Pi * 8
	oscZeta  = 0.3
)

// oscUnit is the oscillator's acceleration sd for a unit drive.
var oscUnit = func() float64 {
	r := rand.New(rand.NewPCG(1, 2))
	var x, v, sq float64
	n := 0
	for i := range 200000 {
		a := -oscW0*oscW0*x - 2*oscZeta*oscW0*v
		v += (a + r.NormFloat64()) * dt
		x += v * dt
		if i > 1000 {
			sq += a * a
			n++
		}
	}
	return math.Sqrt(sq / float64(n))
}()

func newHand(seed uint64, accSD, gyroSD, tremA, tremG float64, gbias [3]float64) *hand {
	return &hand{rng: rand.New(rand.NewPCG(seed, seed^0x9e37)), accSD: accSD, gyroSD: gyroSD, tremA: tremA, tremG: tremG,
		off: [3]float64{0.04, -0.06, 0.05}, gbias: gbias}
}

// sample advances the tremor one step and reads the sensor for a body whose
// own world acceleration is wa.
func (h *hand) sample(wa [3]float64) (acc, gyro [3]float32) {
	var ta, th, w [3]float64
	for k := range 3 {
		h.tg[k] = tremRhoG*h.tg[k] + math.Sqrt(1-tremRhoG*tremRhoG)*h.rng.NormFloat64()*h.tremG
		w[k] = h.tg[k] - tremLam*h.th[k]
		h.th[k] += w[k] * dt
		a := -oscW0*oscW0*h.ox[k] - 2*oscZeta*oscW0*h.ov[k]
		h.ov[k] += (a + h.rng.NormFloat64()*h.tremA/oscUnit) * dt
		h.ox[k] += h.ov[k] * dt
		ta[k] = a
	}
	th = h.th
	v := [3]float64{wa[0] + ta[0], wa[1] + ta[1], wa[2] + ta[2] + g}
	c := [3]float64{th[1]*v[2] - th[2]*v[1], th[2]*v[0] - th[0]*v[2], th[0]*v[1] - th[1]*v[0]}
	for k := range 3 {
		acc[k] = float32(v[k] - c[k] + h.off[k] + h.rng.NormFloat64()*h.accSD)
		gyro[k] = float32(h.gbias[k] + w[k] + h.rng.NormFloat64()*h.gyroSD)
	}
	return
}

// rig runs one body through an eskf alone and through a zupt wrapped around
// another eskf, on the same samples.
type rig struct {
	alone, inner eskf.Filter
	z            Filter
}

// newRig makes the filters; calibrated gives them the local gravity the
// sensor reads at rest (the accelerometer's offset in it, as eskf.Config
// asks), uncalibrated leaves StandardGravity, so the offset reads as a
// vertical acceleration of 0.05 m/s² that nothing corrects (tufty's rig).
func newRig(t testing.TB, calibrated bool) *rig {
	t.Helper()
	r := new(rig)
	c := eskf.DefaultConfig()
	if calibrated {
		o := newHand(0, 0, 0, 0, 0, [3]float64{}).off
		c.Gravity = float32(math.Sqrt(o[0]*o[0] + o[1]*o[1] + (g+o[2])*(g+o[2])))
	}
	if err := eskf.Init(&r.alone, c); err != nil {
		t.Fatal(err)
	}
	if err := eskf.Init(&r.inner, c); err != nil {
		t.Fatal(err)
	}
	if err := Init(&r.z, &r.inner, DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	return r
}

// feed gives one sample to the eskf alone and to the wrapper, and returns
// the rest verdict.
func (r *rig) feed(acc, gyro [3]float32) bool {
	r.alone.Update(dt, acc, gyro)
	r.z.Update(dt, acc, gyro)
	return r.z.Resting()
}

func dist(a, b [3]float32) float64 {
	var s float64
	for i := range a {
		d := float64(a[i] - b[i])
		s += d * d
	}
	return math.Sqrt(s)
}

func norm(a [3]float32) float64 { return dist(a, [3]float32{}) }

// held feeds secs seconds of a still body and returns the largest distance
// from where it began: the eskf alone's position, and the wrapper's output.
func (r *rig) held(h *hand, secs float64) (alone, with float64) {
	p0a, p0w := r.alone.P, r.z.Position()
	for range int(secs * rate) {
		acc, gyro := h.sample([3]float64{})
		r.feed(acc, gyro)
		alone = max(alone, dist(r.alone.P, p0a))
		with = max(with, dist(r.z.Position(), p0w))
	}
	return
}

// A badge held still stays where it is (BOUND.md), on zupt's output with
// eskf drifting inside: on a desk 10 mm in 30 s.
func TestStillOnADeskStaysWithin10mm(t *testing.T) {
	for _, cal := range []bool{true, false} {
		for seed := uint64(1); seed <= 4; seed++ {
			h := newHand(seed, 0.02, 0.003, 0, 0, [3]float64{0.004, -0.006, 0.002})
			r := newRig(t, cal)
			r.held(h, 5) // boot
			alone, with := r.held(h, 30)
			t.Logf("calibrated %v seed %d: eskf alone %.1f mm, zupt output %.1f mm in 30 s", cal, seed, alone*1000, with*1000)
			if with > 0.010 {
				t.Errorf("calibrated %v seed %d: output moved %.1f mm in 30 s, want <= 10", cal, seed, with*1000)
			}
		}
	}
}

// A badge held in a still hand, 25 mm in 60 s.
func TestStillInTheHandStaysWithin25mm(t *testing.T) {
	for _, cal := range []bool{true, false} {
		for seed := uint64(1); seed <= 4; seed++ {
			h := newHand(seed, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})
			r := newRig(t, cal)
			r.held(h, 10) // boot
			alone, with := r.held(h, 60)
			t.Logf("calibrated %v seed %d: eskf alone %.1f mm, zupt output %.1f mm in 60 s", cal, seed, alone*1000, with*1000)
			if with > 0.025 {
				t.Errorf("calibrated %v seed %d: output moved %.1f mm in 60 s, want <= 25", cal, seed, with*1000)
			}
		}
	}
}

// stroke is the world acceleration of a minimum-jerk move of d metres in T
// seconds along x, at time t into it.
func stroke(t, d, T float64) [3]float64 {
	s := t / T
	if s < 0 || s > 1 {
		return [3]float64{}
	}
	return [3]float64{d / (T * T) * (60*s - 180*s*s + 120*s*s*s), 0, 0}
}

// Motion is not taken for rest. A 5 cm stroke in 0.7 s is not rest after its
// first samples, peaks near its 0.134 m/s (eskf's response to a hand's
// stroke is short, SPEC.md) and moves the output about 5 cm; a glide at
// 0.3 m/s keeps its speed through a coast where the force is steady and only
// the speed tells it from rest, and a coast past MaxGlide is rest.
func TestMotionKeepsItsVelocity(t *testing.T) {
	h := newHand(7, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})
	r := newRig(t, true)
	r.held(h, 10)
	p0 := r.z.Position()
	var peak float64
	for i := range int(0.7*rate) + 1 {
		acc, gyro := h.sample(stroke(float64(i)*dt, 0.05, 0.7))
		// the first samples of a stroke are too gentle to tell from rest
		if r.feed(acc, gyro) && i > 10 {
			t.Fatalf("stroke sample %d taken for rest", i)
		}
		peak = max(peak, norm(r.z.Velocity()))
	}
	if peak < 0.08 || peak > 0.16 {
		t.Errorf("the stroke's peak speed %.3f m/s, want 0.08-0.16 (0.134 ideal)", peak)
	}
	r.held(h, 3)
	if d := dist(r.z.Position(), p0); d < 0.02 || d > 0.06 {
		t.Errorf("the stroke moved the output %.1f cm, want 2-6 (5 ideal)", d*100)
	}

	// up to 0.3 m/s over 0.5 s, a coast of 0.8 s (under MaxGlide), then down
	const vmax = 0.3
	glide := func(t float64) [3]float64 {
		switch {
		case t < 0.5:
			return [3]float64{vmax / 0.5, 0, 0}
		case t < 1.3:
			return [3]float64{}
		case t < 1.8:
			return [3]float64{-vmax / 0.5, 0, 0}
		}
		return [3]float64{}
	}
	var vStart float64
	vMin := math.Inf(1)
	for i := range int(1.8 * rate) {
		acc, gyro := h.sample(glide(float64(i) * dt))
		resting := r.feed(acc, gyro)
		if i == int(0.55*rate) {
			vStart = norm(r.z.Velocity())
		}
		if i >= int(0.55*rate) && i < int(1.3*rate) {
			if resting {
				t.Fatalf("glide sample %d (coast) taken for rest", i)
			}
			vMin = min(vMin, norm(r.z.Velocity()))
		}
	}
	if vStart < 0.15 || vMin < 0.8*vStart {
		t.Errorf("coast: speed %.3f m/s at its start, down to %.3f; want over 0.15 and kept", vStart, vMin)
	}

	// a coast past MaxGlide is rest: the limit SPEC.md names
	r2 := newRig(t, true)
	h2 := newHand(8, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})
	r2.held(h2, 10)
	var rested bool
	for i := range int(4 * rate) {
		wa := [3]float64{}
		if i < 50 {
			wa[0] = vmax / 0.5
		}
		acc, gyro := h2.sample(wa)
		rested = r2.feed(acc, gyro)
	}
	if !rested {
		t.Error("a 3.5 s coast was never taken for rest, want rest after MaxGlide")
	}
}

// After a stroke the body is at rest and holds still: within MaxGlide+0.5 s
// of its end the rest is entered, the output velocity is exactly zero, and
// the output position stays where the rest began, while eskf itself keeps
// drifting inside.
func TestStrokeThenRestHoldsThePosition(t *testing.T) {
	for _, cal := range []bool{true, false} {
		h := newHand(9, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})
		r := newRig(t, cal)
		r.held(h, 10)
		for i := range int(0.7*rate) + 1 {
			acc, gyro := h.sample(stroke(float64(i)*dt, 0.05, 0.7))
			r.feed(acc, gyro)
		}
		entered := -1
		var pRest [3]float32
		was := false
		for i := range int(20 * rate) {
			acc, gyro := h.sample([3]float64{})
			resting := r.feed(acc, gyro)
			if resting && !was { // a rest begins: its position is held from here
				pRest = r.z.Position()
				if entered < 0 {
					entered = i
				}
			}
			was = resting
			if resting && (r.z.Velocity() != [3]float32{} || r.z.Position() != pRest) {
				t.Fatalf("calibrated %v, at rest, sample %d: velocity %v, position moved %.2g m", cal, i, r.z.Velocity(), dist(r.z.Position(), pRest))
			}
		}
		limit := int((DefaultConfig().MaxGlide + 0.5) * rate)
		t.Logf("calibrated %v: rest entered %d samples after the stroke; eskf inside has drifted %.2f m from the output", cal, entered, dist(r.inner.P, r.z.Position()))
		if entered < 0 || entered > limit {
			t.Errorf("calibrated %v: rest entered %d samples after the stroke, want within %d", cal, entered, limit)
		}
	}
}

// Rest is entered after StillTime of looking still, not before, and left on
// the first sample that does not look still: a push, and a turn.
func TestRestIsEnteredAndLeft(t *testing.T) {
	h := newHand(3, 0.016, 0.0006, 0, 0, [3]float64{0.004, -0.006, 0.002})
	r := newRig(t, true)
	cfg := DefaultConfig()
	ready := -1
	entered := -1
	for i := range int(10 * rate) {
		acc, gyro := h.sample([3]float64{})
		resting := r.feed(acc, gyro)
		if ready < 0 && r.z.Ready() {
			ready = i
		}
		if resting && entered < 0 {
			entered = i
		}
	}
	if entered < 0 {
		t.Fatal("a still body never entered rest")
	}
	if min := ready + int(cfg.StillTime*rate); entered < min {
		t.Errorf("rest entered at sample %d, before %d (Ready + StillTime)", entered, min)
	}
	if !r.z.Resting() {
		t.Fatal("not resting after 10 s still")
	}

	// a push: 1 m/s² for 0.1 s
	left := -1
	for i := range int(0.5 * rate) {
		wa := [3]float64{}
		if i < 10 {
			wa[0] = 1
		}
		acc, gyro := h.sample(wa)
		if !r.feed(acc, gyro) {
			left = i
			break
		}
	}
	if left < 0 || left > 5 {
		t.Errorf("a push: rest left at sample %d, want within 5", left)
	}

	// settle again, then a turn at 0.5 rad/s about z
	for range 10 * rate {
		acc, gyro := h.sample([3]float64{})
		r.feed(acc, gyro)
	}
	if !r.z.Resting() {
		t.Fatal("not resting again after the push")
	}
	left = -1
	for i := range int(0.5 * rate) {
		acc, gyro := h.sample([3]float64{})
		gyro[2] += 0.5
		if !r.feed(acc, gyro) {
			left = i
			break
		}
	}
	if left < 0 || left > 5 {
		t.Errorf("a turn: rest left at sample %d, want within 5", left)
	}
}

// The wrapper is an estimator.Motion and passes the conformance suite
// (estimatortest, ce789015), set up as eskf's own is: a calibration's prior.
func TestConformance(t *testing.T) {
	estimatortest.Motion(t, func(t *testing.T) estimator.Motion {
		in := new(eskf.Filter)
		if err := eskf.Init(in, eskf.DefaultConfig()); err != nil {
			t.Fatal(err)
		}
		fit := calib.Fit{RMS: 0.01, Scale: [3]float32{1, 1, 1}}
		in.Prior(&fit, 0)
		z := new(Filter)
		if err := Init(z, in, DefaultConfig()); err != nil {
			t.Fatal(err)
		}
		return z
	})
}

// zupt only reads the filter it wraps: its non-test files import neither
// eskf nor anything else that could take a concrete filter, and assign to
// no field reached through the wrapped estimator.
func TestNeverWritesTheWrappedFilter(t *testing.T) {
	fset := token.NewFileSet()
	pkgs, err := parser.ParseDir(fset, ".", func(fi os.FileInfo) bool { return !strings.HasSuffix(fi.Name(), "_test.go") }, 0)
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range pkgs {
		for name, f := range p.Files {
			for _, im := range f.Imports {
				if strings.HasSuffix(strings.Trim(im.Path.Value, `"`), "/nav/eskf") {
					t.Errorf("%s imports %s", name, im.Path.Value)
				}
			}
			// root returns the identifier at the base of a selector chain.
			ast.Inspect(f, func(n ast.Node) bool {
				var lhs []ast.Expr
				switch s := n.(type) {
				case *ast.AssignStmt:
					lhs = s.Lhs
				case *ast.IncDecStmt:
					lhs = []ast.Expr{s.X}
				default:
					return true
				}
				for _, e := range lhs {
					for {
						switch x := e.(type) {
						case *ast.SelectorExpr:
							if x.Sel.Name == "inner" {
								t.Errorf("%s: %s assigns through the wrapped filter", name, fset.Position(n.Pos()))
							}
							e = x.X
							continue
						case *ast.IndexExpr:
							e = x.X
							continue
						case *ast.StarExpr:
							e = x.X
							continue
						case *ast.ParenExpr:
							e = x.X
							continue
						}
						break
					}
				}
				return true
			})
		}
	}
}

// Update allocates nothing, before and at rest.
func TestUpdateAllocatesNothing(t *testing.T) {
	h := newHand(5, 0.016, 0.0006, 0.031, 0.016, [3]float64{0.01, -0.006, 0.008})
	r := newRig(t, true)
	r.held(h, 5)
	acc, gyro := h.sample([3]float64{})
	if n := testing.AllocsPerRun(200, func() { r.feed(acc, gyro) }); n != 0 {
		t.Errorf("%v allocations per sample, want 0", n)
	}
}

// A sample the wrapped filter refused changes nothing here either.
func TestRefusedSampleChangesNothing(t *testing.T) {
	h := newHand(2, 0.016, 0.0006, 0, 0, [3]float64{})
	r := newRig(t, true)
	r.held(h, 10)
	if !r.z.Resting() {
		t.Fatal("not at rest")
	}
	v, p, resting := r.z.Velocity(), r.z.Position(), r.z.Resting()
	acc, gyro := h.sample([3]float64{})
	nan := float32(math.NaN())
	for _, b := range []struct {
		dt   float32
		a, w [3]float32
	}{{dt, [3]float32{nan, acc[1], acc[2]}, gyro}, {0, acc, gyro}, {-dt, acc, gyro}} {
		if err := r.z.Update(b.dt, b.a, b.w); !errors.Is(err, estimator.ErrSample) {
			t.Errorf("bad sample: %v, want ErrSample", err)
		}
		if r.z.Velocity() != v || r.z.Position() != p || r.z.Resting() != resting {
			t.Error("a refused sample changed the output")
		}
	}
}

// An invalid configuration, or no wrapped estimator, is refused and leaves
// the Filter as it was.
func TestInitRefusesBadConfigs(t *testing.T) {
	good := DefaultConfig()
	nan := float32(math.NaN())
	in := new(eskf.Filter)
	if err := eskf.Init(in, eskf.DefaultConfig()); err != nil {
		t.Fatal(err)
	}
	for name, mut := range map[string]func(*Config){
		"zero StillGyro":       func(c *Config) { c.StillGyro = 0 },
		"zero GyroTime":        func(c *Config) { c.GyroTime = 0 },
		"negative StillForce":  func(c *Config) { c.StillForce = -1 },
		"zero ForceTime":       func(c *Config) { c.ForceTime = 0 },
		"AvgTime <= ForceTime": func(c *Config) { c.AvgTime = c.ForceTime },
		"zero StillTime":       func(c *Config) { c.StillTime = 0 },
		"zero MoveSpeed":       func(c *Config) { c.MoveSpeed = 0 },
		"MaxGlide < StillTime": func(c *Config) { c.MaxGlide = c.StillTime / 2 },
		"NaN":                  func(c *Config) { c.StillGyro = nan },
		"infinite MaxGlide":    func(c *Config) { c.MaxGlide = float32(math.Inf(1)) },
		"NaN gyro bias":        func(c *Config) { c.GyroBias[1] = nan },
	} {
		c := good
		mut(&c)
		var z Filter
		if err := Init(&z, in, c); err != ErrConfig {
			t.Errorf("%s: Init returned %v, want ErrConfig", name, err)
		}
	}
	var z Filter
	if err := Init(&z, nil, good); err != ErrConfig {
		t.Errorf("nil wrapped estimator: Init returned %v, want ErrConfig", err)
	}
	if err := Init(&z, in, good); err != nil {
		t.Errorf("DefaultConfig refused: %v", err)
	}
}
