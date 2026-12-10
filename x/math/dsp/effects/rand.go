package effects

import "math"

// Rand is a SplitMix64 generator: small, allocation-free, and the same on
// every target, so a seed gives the same noise on the host and on the Pico.
// The zero value is a valid generator (seed 0).
type Rand struct{ s uint64 }

// NewRand returns a generator seeded with seed.
func NewRand(seed uint64) Rand { return Rand{s: seed} }

// Uint64 returns the next 64 random bits.
func (r *Rand) Uint64() uint64 {
	r.s += 0x9E3779B97F4A7C15
	z := r.s
	z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ^ (z >> 27)) * 0x94D049BB133111EB
	return z ^ (z >> 31)
}

// Float64 returns a number in [0, 1).
func (r *Rand) Float64() float64 {
	return float64(r.Uint64()>>11) * (1.0 / (1 << 53))
}

// Distribution draws a value, given a generator.
type Distribution interface {
	Sample(r *Rand) float64
}

// Exponential is the gap between events of a Poisson process with the given
// mean: the arrivals are Poisson when the gaps are Exponential. A mean of 0.1
// gives 10 events per second.
type Exponential struct {
	Mean float64
}

// Sample implements Distribution.
func (e Exponential) Sample(r *Rand) float64 {
	return -e.Mean * math.Log(1-r.Float64())
}

// Weibull is the strength distribution of an event. Shape is the care of the
// gear: small shapes spread the strengths widely (old or abused), large ones
// cluster them near Scale (cared for). Shape 1 is exponential.
type Weibull struct {
	Shape, Scale float64
}

// Sample implements Distribution. The result is never negative.
func (w Weibull) Sample(r *Rand) float64 {
	return w.Scale * math.Pow(-math.Log(1-r.Float64()), 1/w.Shape)
}
