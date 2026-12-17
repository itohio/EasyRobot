package zupt

import (
	"errors"

	"github.com/itohio/EasyRobot/x/math/nav/estimator"
)

// ErrConfig reports an invalid Config, or no estimator to wrap.
var ErrConfig = errors.New("zupt: invalid configuration")

// Config holds the rest test's thresholds (SPEC.md).
type Config struct {
	GyroBias   [3]float32
	Gravity    float32
	StillGyro  float32
	GyroTime   float32
	StillForce float32
	ForceTime  float32
	AvgTime    float32
	StillTime  float32
	MoveSpeed  float32
	MaxGlide   float32
	Window     float32
	StepAccel  float32
	StepVel    float32
	ExitLag    float32
}

// DefaultConfig is not filled in yet.
func DefaultConfig() Config { return Config{} }

// Filter passes the wrapped estimator through (a stub).
type Filter struct{ inner estimator.Motion }

// Init wraps inner.
func Init(z *Filter, inner estimator.Motion, c Config) error {
	*z = Filter{inner: inner}
	return nil
}

func (z *Filter) Update(dt float32, acc, gyro [3]float32) error { return z.inner.Update(dt, acc, gyro) }
func (z *Filter) Attitude() [4]float32                          { return z.inner.Attitude() }
func (z *Filter) Ready() bool                                   { return z.inner.Ready() }
func (z *Filter) Velocity() [3]float32                          { return z.inner.Velocity() }
func (z *Filter) Position() [3]float32                          { return z.inner.Position() }
func (z *Filter) Resting() bool                                 { return false }
