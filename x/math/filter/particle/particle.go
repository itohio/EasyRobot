// Package particle is a generic Monte Carlo localisation filter (SPEC.md). This file is the STUB API of ER-PARTICLE-RED-1: the
// exported surface of SPEC.md item 1 with bodies that return zero values, so that the tests compile and fail.
package particle

import (
	"math/rand/v2"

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

// Filter is the particle filter.
type Filter[S, U, Z any] struct{}

var _ filter.Filter[Input[float32, float32], Estimate[float32]] = (*Filter[float32, float32, float32])(nil)

// New returns a filter. STUB.
func New[S, U, Z any](cfg Config[S], m Motion[S, U], s Sensor[S, Z]) *Filter[S, U, Z] {
	return &Filter[S, U, Z]{}
}

// Update is Predict then, if HasMeas, Correct. STUB.
func (f *Filter[S, U, Z]) Update(timestep float32, in Input[U, Z]) {}

// Predict moves every particle. STUB.
func (f *Filter[S, U, Z]) Predict(u U, dt float32) {}

// Correct weights every particle and resamples when ESS < ResampleAt x N. STUB.
func (f *Filter[S, U, Z]) Correct(z Z) {}

// Reset redraws every particle from Init. STUB.
func (f *Filter[S, U, Z]) Reset() {}

// Input returns the last input. STUB.
func (f *Filter[S, U, Z]) Input() Input[U, Z] { return Input[U, Z]{} }

// Output returns the estimate. STUB.
func (f *Filter[S, U, Z]) Output() Estimate[S] { return Estimate[S]{} }

// Particles returns the particles, read only. STUB.
func (f *Filter[S, U, Z]) Particles() []S { return nil }

// Weights returns the weights, read only. STUB.
func (f *Filter[S, U, Z]) Weights() []float32 { return nil }
