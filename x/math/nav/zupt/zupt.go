package zupt

import (
	"errors"

	"github.com/chewxy/math32"

	"github.com/itohio/EasyRobot/x/math/nav/estimator"
)

// ErrConfig reports an invalid Config, or no estimator to wrap.
var ErrConfig = errors.New("zupt: invalid configuration")

// Config holds the rest test's thresholds (SPEC.md).
type Config struct {
	GyroBias   [3]float32 // rad/s: the calibration's gyro bias, zero without one (never learnt at rest: a slow turn would be learnt as bias)
	Gravity    float32    // m/s²: local gravity as the accelerometer reads it at rest, the mean |f| a calibration measures (eskf.Config.Gravity; StandardGravity without one)
	StillGyro  float32    // rad/s: the rate less GyroBias, low-passed over GyroTime, under this is quiet
	GyroTime   float32    // s: the rate's low-pass
	StillForce float32    // m/s²: the force averaged over ForceTime within this of its AvgTime average is steady (a push or a stroke's strong part ends rest at once)
	ForceTime  float32    // s: the short force average (a hand's 8 Hz tremor averages out in it)
	AvgTime    float32    // s: the long force average, the reference
	StillTime  float32    // s: looking still (quiet, steady and windowed) this long is rest
	MoveSpeed  float32    // m/s: a body faster than this that looks still is a stroke's middle, not rest yet
	MaxGlide   float32    // s: looking still this long is rest whatever the speed (a velocity error left by a stroke must not keep rest away for ever)
	Window     float32    // s: the rest window; its newer and older halves are compared (at most ringLen/2-1 samples)
	StepAccel  float32    // m/s²: the world acceleration's mean over the window's newer half differs from the older half's by less than this at rest. A constant bias (a tilt error, an offset) cancels in the difference; a stroke's two lobes of opposite sign do not
	StepVel    float32    // m/s: the wrapped velocity's second difference over the window, v(now) - 2 v(half ago) + v(window ago), is under this at rest: the velocity a stroke's lobe builds, with a constant drift's slope removed
	ExitLag    float32    // s: when the instant tests end a rest, the offsets are the wrapped values this long ago (a stroke's first samples looked still); the window test, which sees a gentle stroke late, takes the whole window
}

// DefaultConfig is the rest test of SPEC.md: Window 1.5 s, StepAccel 0.05
// m/s² and StepVel 0.04 m/s, set from a hand's noise (SPEC.md, the table).
func DefaultConfig() Config {
	return Config{
		Gravity:   estimator.StandardGravity,
		StillGyro: 0.05, GyroTime: 0.1,
		StillForce: 0.1, ForceTime: 0.05, AvgTime: 0.5,
		StillTime: 0.3, MoveSpeed: 0.1, MaxGlide: 1,
		Window: 1.5, StepAccel: 0.05, StepVel: 0.04, ExitLag: 0.2,
	}
}

func (c *Config) valid() bool {
	pos := c.Gravity > 0 && c.StillGyro > 0 && c.GyroTime > 0 && c.StillForce > 0 && c.ForceTime > 0 &&
		c.AvgTime > c.ForceTime && c.StillTime > 0 && c.MoveSpeed > 0 && c.MaxGlide >= c.StillTime &&
		c.Window > 0 && c.StepAccel > 0 && c.StepVel > 0 && c.ExitLag >= 0 && c.ExitLag <= c.Window
	sum := c.StillGyro + c.GyroTime + c.StillForce + c.ForceTime + c.AvgTime + c.StillTime + c.MoveSpeed + c.MaxGlide +
		c.GyroBias[0] + c.GyroBias[1] + c.GyroBias[2] + c.Gravity + c.Window + c.StepAccel + c.StepVel + c.ExitLag
	return pos && !math32.IsInf(sum, 0) && !math32.IsNaN(sum)
}

// Filter is an estimator.Motion that wraps another and shows a body at rest
// as still (SPEC.md). It reads the wrapped estimator through estimator.Motion and changes it in two ways only: Update
// hands it each sample unchanged, and Reset restarts it (if it is an estimator.Resetter). It never alters the wrapped
// estimator's output; the offsets are the Filter's own.
type Filter struct {
	inner estimator.Motion
	cfg   Config

	// det judges whether the body is at rest (rest.go), from win, the last Window seconds of the wrapped estimator's
	// output (window.go). The rest of the Filter turns the verdict into the output: the offsets taken from the wrapped
	// velocity and position.
	started bool
	det     restDetector
	win     window

	restN  int        // the samples the current rest has lasted
	vOff   [3]float32 // the velocity offset: the wrapped velocity less the output's
	aDrift [3]float32 // the wrapped velocity's drift per second at the last rest
	pPrev  [3]float32 // the wrapped position at the last sample
	vOut   [3]float32
	pOut   [3]float32
}

// Init wraps inner with c.
func Init(z *Filter, inner estimator.Motion, c Config) error {
	if inner == nil || !c.valid() {
		return ErrConfig
	}
	z.inner, z.cfg = inner, c
	z.clear()
	return nil
}

// clear forgets the rest and the history, in place: a composite literal of
// the whole Filter (11 kB) would be built on the heap on a microcontroller.
func (z *Filter) clear() {
	z.started = false
	z.det = restDetector{}
	z.win.clear()
	z.restN = 0
	z.vOff, z.aDrift, z.pPrev, z.vOut, z.pOut = [3]float32{}, [3]float32{}, [3]float32{}, [3]float32{}, [3]float32{}
}

// New returns a Filter wrapping inner with c. On a microcontroller prefer
// Init: the Filter is 11 kB and a value returned is a second block.
func New(inner estimator.Motion, c Config) (Filter, error) {
	var z Filter
	if err := Init(&z, inner, c); err != nil {
		return Filter{}, err
	}
	return z, nil
}

// Reset forgets the rest, the offsets and the history, so that the next sample
// starts the Filter as a new one's would (the rest window is sized again from
// that sample's dt), and restarts the wrapped estimator if it is an
// estimator.Resetter; one that is not keeps its state, and the output restarts
// from its position. The configuration is kept. Reset is the one thing the
// Filter writes into the wrapped estimator. A Filter that was never Init'ed
// has nothing to reset.
func (z *Filter) Reset() {
	if r, ok := z.inner.(estimator.Resetter); ok {
		r.Reset()
	}
	z.clear()
}

// Attitude returns the wrapped estimator's attitude quaternion [w, x, y, z], unchanged.
func (z *Filter) Attitude() [4]float32 { return z.inner.Attitude() }

// Ready returns the wrapped estimator's Ready; until it is true Update does not run the rest test.
func (z *Filter) Ready() bool { return z.inner.Ready() }

// Velocity returns the output velocity in m/s: zero while Resting, else the wrapped velocity less the offset taken at
// the last rest.
func (z *Filter) Velocity() [3]float32 { return z.vOut }

// Position returns the output position in m: the wrapped position's movement less the velocity offset, held where it
// was while Resting.
func (z *Filter) Position() [3]float32 { return z.pOut }

// Resting reports whether the rest test currently judges the body at rest.
func (z *Filter) Resting() bool { return z.det.resting }

// Update forwards the sample to the wrapped estimator and updates the rest
// test. The rest window is sized in samples from the first sample's dt after
// Init or Reset, so the sample rate is assumed constant: a dt that later
// changes keeps the window's length in samples, not in seconds, and the rest
// test's timing (StillTime, MaxGlide, ExitLag) is still taken from each dt.
func (z *Filter) Update(dt float32, acc, gyro [3]float32) error {
	if err := z.inner.Update(dt, acc, gyro); err != nil {
		return err
	}
	if !z.inner.Ready() {
		return nil
	}
	vE, pE := z.inner.Velocity(), z.inner.Position()
	var w [3]float32
	for i := range w {
		w[i] = gyro[i] - z.cfg.GyroBias[i]
	}
	if !z.started {
		z.start(dt, acc, w, pE)
	}
	dP := [3]float32{pE[0] - z.pPrev[0], pE[1] - z.pPrev[1], pE[2] - z.pPrev[2]}
	z.pPrev = pE

	// the world acceleration less gravity, from the wrapped attitude
	aw := rotate(z.inner.Attitude(), acc)
	aw[2] -= z.cfg.Gravity
	if first := z.win.push(aw, vE, pE); first {
		return nil
	}

	// detect, then correct
	was := z.det.resting
	z.det.update(&z.cfg, &z.win, dt, acc, w, vE, z.vOut)
	switch {
	case was && !z.det.resting:
		z.endRest(dt, vE, pE)
	case z.det.resting:
		z.restN++
		z.vOff, z.vOut = vE, [3]float32{}
	default:
		z.follow(dt, vE, dP)
	}
	return nil
}

// start sizes the rest window from the first sample's dt, and starts the low-passes and the output from the first
// sample.
func (z *Filter) start(dt float32, acc, w, pE [3]float32) {
	z.started = true
	z.det.start(w, acc)
	z.pPrev, z.pOut = pE, pE
	z.win.size(dt, z.cfg.Window)
}

// endRest is the rest ending: the offsets are the wrapped values lag samples ago, before the stroke's first samples;
// the wrapped acceleration drift is read from the rest before them, and carried on.
func (z *Filter) endRest(dt float32, vE, pE [3]float32) {
	lag := int(z.cfg.ExitLag / dt)
	if z.det.byWindow {
		lag = z.win.n
	}
	lag = min(lag, z.restN, z.win.n)
	kL, kO := z.win.back(lag), z.win.back(lag+z.win.n)
	vL, pL := z.win.vHist[kL], z.win.pHist[kL]
	z.aDrift = [3]float32{}
	if span := z.win.n; z.restN >= lag+z.win.n && span > 0 {
		for i := range z.aDrift {
			z.aDrift[i] = (vL[i] - z.win.vHist[kO][i]) / (float32(span) * dt)
		}
	}
	t := float32(lag) * dt
	for i := range z.vOff {
		z.vOff[i] = vL[i] + z.aDrift[i]*t
	}
	for i := range z.pOut {
		z.pOut[i] += pE[i] - pL[i] - vL[i]*t - 0.5*z.aDrift[i]*t*t
		z.vOut[i] = vE[i] - z.vOff[i]
	}
	z.restN = 0
}

// follow is the output in motion: the wrapped velocity and position less the offsets.
func (z *Filter) follow(dt float32, vE, dP [3]float32) {
	for i := range z.pOut {
		z.pOut[i] += dP[i] - z.vOff[i]*dt
		z.vOut[i] = vE[i] - z.vOff[i]
	}
}

// rotate takes v from the sensor frame to the world by the quaternion q [w,x,y,z].
func rotate(q [4]float32, v [3]float32) [3]float32 {
	w, x, y, z := q[0], q[1], q[2], q[3]
	tx := 2 * (y*v[2] - z*v[1])
	ty := 2 * (z*v[0] - x*v[2])
	tz := 2 * (x*v[1] - y*v[0])
	return [3]float32{
		v[0] + w*tx + (y*tz - z*ty),
		v[1] + w*ty + (z*tx - x*tz),
		v[2] + w*tz + (x*ty - y*tx),
	}
}

func blend(s *[3]float32, x [3]float32, k float32) {
	for i := range s {
		s[i] += (x[i] - s[i]) * k
	}
}

func norm2(v [3]float32) float32 { return v[0]*v[0] + v[1]*v[1] + v[2]*v[2] }

func dist2(a, b [3]float32) float32 {
	var s float32
	for i := range a {
		d := a[i] - b[i]
		s += d * d
	}
	return s
}
