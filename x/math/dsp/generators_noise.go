// Noise generators: the noise source, white, pink and brown noise.

package dsp

import (
	"math/rand"
)

// NoiseSource is where the noise generators draw their uniform random numbers.
// Float32 returns a value in [0, 1). *math/rand.Rand satisfies it, so a test
// can pass a seeded one and get the same noise every run; a nil source (the
// default of NewNoise*Generator) means the global math/rand functions.
type NoiseSource interface {
	Float32() float32
}

// draw returns the next uniform number from src, or from the global source
// when src is nil.
func draw(src NoiseSource) float32 {
	if src != nil {
		return src.Float32()
	}
	return rand.Float32()
}

// NoiseWhiteGenerator generates white noise
type NoiseWhiteGenerator struct {
	amplitude float32
	src       NoiseSource
}

// NewNoiseWhiteGenerator creates a new white noise generator that draws from
// the global math/rand source.
func NewNoiseWhiteGenerator(amplitude float32) NoiseWhiteGenerator {
	return NoiseWhiteGenerator{
		amplitude: amplitude,
	}
}

// NewNoiseWhiteGeneratorWithSource is NewNoiseWhiteGenerator drawing from src,
// so the output can be reproduced. A nil src is the global source.
func NewNoiseWhiteGeneratorWithSource(amplitude float32, src NoiseSource) NoiseWhiteGenerator {
	return NoiseWhiteGenerator{
		amplitude: amplitude,
		src:       src,
	}
}

// GenerateWithOp is the common generation function that takes a binary operation closure
func (g *NoiseWhiteGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination: prove to compiler that dst has at least n elements
	_ = dst[n-1]
	dst = dst[:n]

	// Reverse doesn't make sense for noise, but we support it for interface consistency
	if reverse {
		for i := range n {
			idx := n - 1 - i
			value := g.amplitude * (draw(g.src)*2 - 1)
			op(&dst[idx], value)
		}
	} else {
		for i := range n {
			value := g.amplitude * (draw(g.src)*2 - 1)
			op(&dst[i], value)
		}
	}
	return n
}

// Generate fills dst with white noise samples (overwrite)
func (g *NoiseWhiteGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds white noise samples to the dst slice (in-place addition)
func (g *NoiseWhiteGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}

// NoisePinkGenerator generates pink noise (1/f noise)
type NoisePinkGenerator struct {
	amplitude float32
	src       NoiseSource
	// Filter state
	y1, y2, y3, y4, y5 float32
	// Filter coefficients
	b0, b1, b2, b3, b4, b5 float32
}

// NewNoisePinkGenerator creates a new pink noise generator that draws from
// the global math/rand source.
func NewNoisePinkGenerator(amplitude float32) NoisePinkGenerator {
	return NewNoisePinkGeneratorWithSource(amplitude, nil)
}

// NewNoisePinkGeneratorWithSource is NewNoisePinkGenerator drawing from src,
// so the output can be reproduced. A nil src is the global source.
func NewNoisePinkGeneratorWithSource(amplitude float32, src NoiseSource) NoisePinkGenerator {
	return NoisePinkGenerator{
		amplitude: amplitude,
		src:       src,
		b0:        0.99886,
		b1:        -2.49482,
		b2:        1.44331,
		b3:        -0.44419,
		b4:        0.05081,
		b5:        -0.00226,
	}
}

// GenerateWithOp is the common generation function that takes a binary operation closure
func (g *NoisePinkGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination: prove to compiler that dst has at least n elements
	_ = dst[n-1]
	dst = dst[:n]

	// Reverse doesn't make sense for noise, but we support it for interface consistency
	if reverse {
		for i := range n {
			idx := n - 1 - i
			white := g.amplitude * (draw(g.src)*2 - 1)
			y0 := g.b0*white + g.b1*g.y1 + g.b2*g.y2 + g.b3*g.y3 + g.b4*g.y4 + g.b5*g.y5
			op(&dst[idx], y0)

			// Update filter state
			g.y5 = g.y4
			g.y4 = g.y3
			g.y3 = g.y2
			g.y2 = g.y1
			g.y1 = y0
		}
	} else {
		for i := range n {
			white := g.amplitude * (draw(g.src)*2 - 1)
			y0 := g.b0*white + g.b1*g.y1 + g.b2*g.y2 + g.b3*g.y3 + g.b4*g.y4 + g.b5*g.y5
			op(&dst[i], y0)

			// Update filter state
			g.y5 = g.y4
			g.y4 = g.y3
			g.y3 = g.y2
			g.y2 = g.y1
			g.y1 = y0
		}
	}
	return n
}

// Generate fills dst with pink noise samples (overwrite contents)
func (g *NoisePinkGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add fills dst with pink noise samples (sums into existing buffer)
func (g *NoisePinkGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}

// NoiseBrownGenerator generates brown noise (1/f^2 noise)
type NoiseBrownGenerator struct {
	amplitude   float32
	src         NoiseSource
	accumulator float32
	prev        float32
}

// NewNoiseBrownGenerator creates a new brown noise generator that draws from
// the global math/rand source.
func NewNoiseBrownGenerator(amplitude float32) NoiseBrownGenerator {
	return NewNoiseBrownGeneratorWithSource(amplitude, nil)
}

// NewNoiseBrownGeneratorWithSource is NewNoiseBrownGenerator drawing from src,
// so the output can be reproduced. A nil src is the global source.
func NewNoiseBrownGeneratorWithSource(amplitude float32, src NoiseSource) NoiseBrownGenerator {
	return NoiseBrownGenerator{
		amplitude:   amplitude,
		src:         src,
		accumulator: 0,
		prev:        0,
	}
}

// GenerateWithOp is the common generation function that takes a binary operation closure
func (g *NoiseBrownGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination: prove to compiler that dst has at least n elements
	_ = dst[n-1]
	dst = dst[:n]

	// Reverse doesn't make sense for noise, but we support it for interface consistency
	if reverse {
		for i := range n {
			idx := n - 1 - i
			white := g.amplitude * (draw(g.src)*2 - 1)
			g.accumulator += white * 0.02

			// High-pass filter to remove DC component
			var value float32
			if idx < n-1 {
				value = g.accumulator - g.prev*0.99
			} else {
				value = g.accumulator
			}
			op(&dst[idx], value)
			g.prev = value

			// Normalize to prevent drift
			if g.accumulator > g.amplitude {
				g.accumulator = g.amplitude
			} else if g.accumulator < -g.amplitude {
				g.accumulator = -g.amplitude
			}
		}
	} else {
		for i := range n {
			white := g.amplitude * (draw(g.src)*2 - 1)
			g.accumulator += white * 0.02

			// High-pass filter to remove DC component
			var value float32
			if i > 0 {
				value = g.accumulator - g.prev*0.99
			} else {
				value = g.accumulator
			}
			op(&dst[i], value)
			g.prev = value

			// Normalize to prevent drift
			if g.accumulator > g.amplitude {
				g.accumulator = g.amplitude
			} else if g.accumulator < -g.amplitude {
				g.accumulator = -g.amplitude
			}
		}
	}
	return n
}

// Generate fills dst with brown noise samples
func (g *NoiseBrownGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds brown noise samples to dst (additive generation)
func (g *NoiseBrownGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}
