package dsp

import (
	"github.com/chewxy/math32"
)

// GeneratorAssignOp is the operation function type for GenerateWithOp
// It allows direct modification of destination elements via pointer
type GeneratorAssignOp func(d *float32, value float32)

// Generator is the interface for all signal generators
type Generator interface {
	// Overwrites dst with generated samples
	Generate(dst []float32) int
	// Adds generated samples to dst samples
	Add(dst []float32) int
	// Applies assignment operation to dst samples
	// reverse: if true, generates samples in reverse order
	// op: the assignment operation to apply to each destination element
	GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int
}

// Correlator is the interface for generators that support correlation
type Correlator interface {
	Correlate(dst, samples []float32) int
}

// A generator that stops implementing what it provides today fails to compile here, not in a caller.
var (
	_ Generator = (*SquareGenerator)(nil)
	_ Generator = (*TriangleGenerator)(nil)
	_ Generator = (*NoiseWhiteGenerator)(nil)
	_ Generator = (*NoisePinkGenerator)(nil)
	_ Generator = (*NoiseBrownGenerator)(nil)
	_ Generator = (*ConstantGenerator)(nil)
	_ Generator = (*RampGenerator)(nil)
	_ Generator = (*GaussianGenerator)(nil)
	_ Generator = (*ChirpGenerator)(nil)
	_ Generator = (*LogarithmicChirpGenerator)(nil)
	_ Generator = (*PinkChirpGenerator)(nil)
	_ Generator = (*PinkLogarithmicChirpGenerator)(nil)
	_ Generator = (*SineGenerator)(nil)
	_ Generator = (*CosineGenerator)(nil)
	_ Generator = (*SincGenerator)(nil)
	_ Generator = (*RaisedCosineGenerator)(nil)

	_ Correlator = (*ChirpGenerator)(nil)
	_ Correlator = (*LogarithmicChirpGenerator)(nil)
	_ Correlator = (*SineGenerator)(nil)
	_ Correlator = (*CosineGenerator)(nil)
	_ Correlator = (*RaisedCosineGenerator)(nil)
)

// SquareGenerator generates a square wave signal
type SquareGenerator struct {
	sampleRate float32
	frequency  float32
	amplitude  float32
	period     float32
	time       float32
}

// NewSquareGenerator creates a new square wave generator
func NewSquareGenerator(sampleRate, frequency, amplitude float32) SquareGenerator {
	period := sampleRate / frequency
	return SquareGenerator{
		sampleRate: sampleRate,
		frequency:  frequency,
		amplitude:  amplitude,
		period:     period,
		time:       0,
	}
}

// GenerateWithOp is the common generation function that takes a binary operation closure and reverse flag
func (g *SquareGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination: prove to compiler that dst has at least n elements
	_ = dst[n-1]
	dst = dst[:n]

	dt := 1.0 / g.sampleRate
	period := 1.0 / g.frequency
	halfPeriod := period * 0.5

	if reverse {
		// Reverse path: generate samples in reverse time order
		startTime := g.time + float32(n-1)*dt
		for i := range n {
			t := startTime - float32(i)*dt
			// Wrap time to [0, period)
			for t >= period {
				t -= period
			}
			for t < 0 {
				t += period
			}
			var value float32
			if t < halfPeriod {
				value = g.amplitude
			} else {
				value = -g.amplitude
			}
			op(&dst[n-1-i], value)
		}
		g.time += float32(n) * dt
	} else {
		// Forward path: generate samples in normal time order
		for i := range n {
			// Avoid Mod by using direct time wrapping (faster than Mod)
			t := g.time
			if t >= period {
				// Fast path: subtract period until in range
				t -= period * math32.Floor(t/period)
			} else if t < 0 {
				// Handle negative (shouldn't happen normally)
				t += period * math32.Ceil(-t/period)
			}

			var value float32
			if t < halfPeriod {
				value = g.amplitude
			} else {
				value = -g.amplitude
			}
			op(&dst[i], value)
			g.time += dt
		}
	}

	return n
}

// Generate fills dst with square wave samples
func (g *SquareGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds square wave samples to dst (additive generation)
func (g *SquareGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}

// TriangleGenerator generates a triangle wave signal
type TriangleGenerator struct {
	sampleRate float32
	frequency  float32
	amplitude  float32
	period     float32
	time       float32
}

// NewTriangleGenerator creates a new triangle wave generator
func NewTriangleGenerator(sampleRate, frequency, amplitude float32) TriangleGenerator {
	period := sampleRate / frequency
	return TriangleGenerator{
		sampleRate: sampleRate,
		frequency:  frequency,
		amplitude:  amplitude,
		period:     period,
		time:       0,
	}
}

// GenerateWithOp is the common generation function that takes a binary operation closure and reverse flag
func (g *TriangleGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination: prove to compiler that dst has at least n elements
	_ = dst[n-1]
	dst = dst[:n]

	dt := 1.0 / g.sampleRate

	if reverse {
		// Reverse path: generate samples in reverse time order
		startTime := g.time + float32(n-1)*dt
		for i := range n {
			t := (startTime - float32(i)*dt) * g.frequency
			// Wrap to [0, 1)
			for t >= 1.0 {
				t -= 1.0
			}
			for t < 0 {
				t += 1.0
			}
			value := triangleValue(g.amplitude, t)
			op(&dst[n-1-i], value)
		}
		g.time += float32(n) * dt
	} else {
		// Forward path: generate samples in normal time order
		for i := range n {
			// Avoid Mod by using direct time wrapping
			t := g.time * g.frequency
			if t >= 1.0 {
				// Fast path: subtract period until in range
				t -= math32.Floor(t)
			} else if t < 0 {
				// Handle negative (shouldn't happen normally)
				t += math32.Ceil(-t)
			}
			value := triangleValue(g.amplitude, t)
			op(&dst[i], value)
			g.time += dt
		}
	}

	return n
}

// Generate fills dst with triangle wave samples
func (g *TriangleGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds triangle wave samples to dst (additive generation)
func (g *TriangleGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}

func triangleValue(amplitude, phase float32) float32 {
	if phase < 0.5 {
		return -amplitude + 4*amplitude*phase
	}
	return 3*amplitude - 4*amplitude*phase
}
