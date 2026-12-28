package dsp

import (
	"math"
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

// Source is the part of Generator that overwrites a buffer with generated samples. A caller that only generates takes a
// Source, not a Generator.
type Source interface {
	// Generate overwrites dst with generated samples and returns how many it wrote.
	Generate(dst []float32) int
}

// Adder is the part of Generator that mixes generated samples into a buffer. A caller that only layers a signal over
// existing samples takes an Adder, not a Generator.
type Adder interface {
	// Add adds generated samples to dst samples and returns how many it added.
	Add(dst []float32) int
}

// OpGenerator is the part of Generator that applies a caller's operation to each destination element. A caller that
// only does that (a modulator mixing a carrier into a buffer) takes an OpGenerator, not a Generator.
type OpGenerator interface {
	// GenerateWithOp applies op to dst samples with the generated ones, in reverse order when reverse is true, and
	// returns how many it produced.
	GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int
}

// Correlator is the interface for generators that support correlation
type Correlator interface {
	Correlate(dst, samples []float32) int
}

// A generator that stops implementing what it provides today fails to compile here, not in a caller.
var (
	// Generator provides every narrow interface, so every generator below does too.
	_ Source      = Generator(nil)
	_ Adder       = Generator(nil)
	_ OpGenerator = Generator(nil)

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

// cycleFraction returns the position of sample n (n >= 0) within the period of a wave of the given frequency, in [0, 1).
// It is computed from the sample count in float64, so it does not drift however long the generator runs: accumulating the
// time or the phase in float32 loses a sample's worth of phase within seconds at audio rates.
func cycleFraction(n int64, frequency, sampleRate float32) float64 {
	c := float64(n) * float64(frequency) / float64(sampleRate)
	return c - math.Floor(c)
}

// SquareGenerator generates a square wave signal
type SquareGenerator struct {
	sampleRate float32
	frequency  float32
	amplitude  float32
	count      int64 // samples generated so far
}

// NewSquareGenerator creates a new square wave generator
func NewSquareGenerator(sampleRate, frequency, amplitude float32) SquareGenerator {
	return SquareGenerator{
		sampleRate: sampleRate,
		frequency:  frequency,
		amplitude:  amplitude,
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

	// The first half of each period is +amplitude, the second half -amplitude. dst[i] is sample count+i
	// whichever way the loop runs.
	for j := range n {
		idx := j
		if reverse {
			idx = n - 1 - j
		}
		value := g.amplitude
		if cycleFraction(g.count+int64(idx), g.frequency, g.sampleRate) >= 0.5 {
			value = -g.amplitude
		}
		op(&dst[idx], value)
	}
	g.count += int64(n)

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
	count      int64 // samples generated so far
}

// NewTriangleGenerator creates a new triangle wave generator
func NewTriangleGenerator(sampleRate, frequency, amplitude float32) TriangleGenerator {
	return TriangleGenerator{
		sampleRate: sampleRate,
		frequency:  frequency,
		amplitude:  amplitude,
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

	// dst[i] is sample count+i whichever way the loop runs.
	for j := range n {
		idx := j
		if reverse {
			idx = n - 1 - j
		}
		phase := float32(cycleFraction(g.count+int64(idx), g.frequency, g.sampleRate))
		op(&dst[idx], triangleValue(g.amplitude, phase))
	}
	g.count += int64(n)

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
