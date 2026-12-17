package zupt

import (
	"errors"

	"github.com/chewxy/math32"

	"github.com/itohio/EasyRobot/x/math/nav/estimator"
)

// ErrConfig reports an invalid Config, or no estimator to wrap.
var ErrConfig = errors.New("zupt: invalid configuration")

// Config holds the rest test's thresholds. The defaults are ER-ZUPT-1's
// (SPEC.md).
type Config struct {
	GyroBias   [3]float32 // rad/s: the calibration's gyro bias, zero without one (never learnt at rest: a slow turn would be learnt as bias)
	StillGyro  float32    // rad/s: the rate less GyroBias, low-passed over GyroTime, under this is quiet
	GyroTime   float32    // s: the rate's low-pass
	StillForce float32    // m/s²: the force averaged over ForceTime within this of its AvgTime average is steady
	ForceTime  float32    // s: the short force average (a hand's 8 Hz tremor averages out in it)
	AvgTime    float32    // s: the long force average, the reference
	StillTime  float32    // s: looking still (quiet and steady) this long is rest
	MoveSpeed  float32    // m/s: a body faster than this that looks still is a stroke's middle, not rest yet
	MaxGlide   float32    // s: looking still this long is rest whatever the speed (a velocity error left by a stroke must not keep rest away for ever)
}

// DefaultConfig is the rest test of ER-ZUPT-1.
func DefaultConfig() Config {
	return Config{
		StillGyro: 0.05, GyroTime: 0.1,
		StillForce: 0.1, ForceTime: 0.05, AvgTime: 0.5,
		StillTime: 0.3, MoveSpeed: 0.1, MaxGlide: 1,
	}
}

func (c *Config) valid() bool {
	pos := c.StillGyro > 0 && c.GyroTime > 0 && c.StillForce > 0 && c.ForceTime > 0 &&
		c.AvgTime > c.ForceTime && c.StillTime > 0 && c.MoveSpeed > 0 && c.MaxGlide >= c.StillTime
	sum := c.StillGyro + c.GyroTime + c.StillForce + c.ForceTime + c.AvgTime + c.StillTime + c.MoveSpeed + c.MaxGlide +
		c.GyroBias[0] + c.GyroBias[1] + c.GyroBias[2]
	return pos && !math32.IsInf(sum, 0) && !math32.IsNaN(sum)
}

// Filter is an estimator.Motion that wraps another and shows a body at rest
// as still (SPEC.md). It reads the wrapped estimator and never writes it. It
// is a value; Init and Update allocate nothing.
type Filter struct {
	inner estimator.Motion
	cfg   Config

	started bool       // the first accepted sample has seeded the averages and offsets
	gyro    [3]float32 // the rate less the bias, low-passed over GyroTime
	short   [3]float32 // the force, low-passed over ForceTime
	long    [3]float32 // the force, low-passed over AvgTime
	stillT  float32    // s the body has looked still
	resting bool

	vOff  [3]float32 // the wrapped velocity at the last rest sample: what it drifted by while the body rested
	pPrev [3]float32 // the wrapped position at the last accepted sample
	vOut  [3]float32 // Velocity
	pOut  [3]float32 // Position
}

// Init wraps inner with c, setting *z in place; an invalid c, or a nil inner,
// is refused (ErrConfig) and leaves *z as it was.
func Init(z *Filter, inner estimator.Motion, c Config) error {
	if inner == nil || !c.valid() {
		return ErrConfig
	}
	*z = Filter{inner: inner, cfg: c}
	return nil
}

// New returns a Filter wrapping inner with c.
func New(inner estimator.Motion, c Config) (Filter, error) {
	var z Filter
	if err := Init(&z, inner, c); err != nil {
		return Filter{}, err
	}
	return z, nil
}

// Attitude is the wrapped estimator's (estimator.Attitude).
func (z *Filter) Attitude() [4]float32 { return z.inner.Attitude() }

// Ready is the wrapped estimator's.
func (z *Filter) Ready() bool { return z.inner.Ready() }

// Velocity in the world, m/s: zero at rest, else the wrapped estimator's
// less the velocity it drifted by in the last rest (estimator.Motion).
func (z *Filter) Velocity() [3]float32 { return z.vOut }

// Position in the world, m: held at rest, else moved by the wrapped
// estimator's change less the drift's own integration (estimator.Motion).
func (z *Filter) Position() [3]float32 { return z.pOut }

// Resting is the verdict after the last Update.
func (z *Filter) Resting() bool { return z.resting }

// Update takes one sample (estimator.Attitude): it is given to the wrapped
// estimator, whose error (estimator.ErrSample) is returned with nothing here
// touched; then rest is judged from the sample and the output set.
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
		z.started = true
		z.gyro, z.short, z.long = w, acc, acc
		z.pPrev, z.pOut = pE, pE
		return nil
	}
	dP := [3]float32{pE[0] - z.pPrev[0], pE[1] - z.pPrev[1], pE[2] - z.pPrev[2]}
	z.pPrev = pE

	blend(&z.gyro, w, dt/(z.cfg.GyroTime+dt))
	blend(&z.short, acc, dt/(z.cfg.ForceTime+dt))
	blend(&z.long, acc, dt/(z.cfg.AvgTime+dt))
	quiet := norm2(z.gyro) < z.cfg.StillGyro*z.cfg.StillGyro
	steady := dist2(z.short, z.long) < z.cfg.StillForce*z.cfg.StillForce
	switch {
	case !quiet || !steady:
		z.stillT, z.resting = 0, false
	default:
		z.stillT += dt
		need := z.cfg.StillTime
		if norm2(z.vOut) > z.cfg.MoveSpeed*z.cfg.MoveSpeed {
			need = z.cfg.MaxGlide
		}
		if z.stillT >= need {
			z.resting = true
		}
	}

	if z.resting {
		z.vOff, z.vOut = vE, [3]float32{}
		return nil
	}
	for i := range z.pOut {
		z.pOut[i] += dP[i] - z.vOff[i]*dt
		z.vOut[i] = vE[i] - z.vOff[i]
	}
	return nil
}

// blend moves *s towards x by k.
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
