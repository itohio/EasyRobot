// The logarithmic chirp generator.

package dsp

import (
	"github.com/chewxy/math32"
)

// LogarithmicChirpGenerator generates a logarithmic chirp signal
type LogarithmicChirpGenerator struct {
	sampleRate float32
	f0         float32 // start frequency
	f1         float32 // end frequency
	amplitude  float32
	time       float32
	dt         float32
	phase      float32
}

// NewLogarithmicChirpGenerator creates a new logarithmic chirp generator
func NewLogarithmicChirpGenerator(sampleRate, f0, f1, amplitude float32) LogarithmicChirpGenerator {
	dt := 1.0 / sampleRate
	return LogarithmicChirpGenerator{
		sampleRate: sampleRate,
		f0:         f0,
		f1:         f1,
		amplitude:  amplitude,
		time:       0,
		dt:         dt,
		phase:      0,
	}
}

// GenerateWithOp is the common generation function that takes a binary operation closure and reverse flag
// For reverse: generates f1->f0 logarithmic chirp (time-reversed version of f0->f1)
func (g *LogarithmicChirpGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination: prove to compiler that dst has at least n elements
	_ = dst[n-1]
	dst = dst[:n]

	T := float32(n) * g.dt
	twoPi := 2 * math32.Pi
	if T <= 0 || g.f0 <= 0 || g.f1 <= 0 {
		return n
	}

	if reverse {
		// Reverse path: generate samples in reverse time order
		// For correlation, we need the time-reversed logarithmic chirp
		// Time-reversed f0->f1 is equivalent to forward f1->f0
		fStart := g.f1
		fBase := g.f1
		ratio := g.f0 / g.f1
		lnRatio := math32.Log(ratio)
		useConstantFreq := lnRatio == 0

		var omega float32
		if useConstantFreq {
			omega = 2 * math32.Pi * fStart / g.sampleRate
		}

		phase := float32(0)
		time := float32(0)

		// Pre-compute incremental frequency update for logarithmic chirp
		// freq(t+dt) = fBase * ratio^((t+dt)/T) = freq(t) * ratio^(dt/T)
		var freq float32
		var ratioPowerIncrement float32
		var phaseIncrementBase float32
		if !useConstantFreq {
			ratioPowerIncrement = math32.Pow(ratio, g.dt/T) // Pre-compute once
			freq = fBase * math32.Pow(ratio, time/T)        // Initial frequency
			phaseIncrementBase = 2 * math32.Pi * g.dt       // Pre-compute 2π*dt
		}

		for i := range n {
			var value float32
			if useConstantFreq {
				value = g.amplitude * math32.Sin(phase)
				phase += omega * g.dt
			} else {
				// Incremental frequency update: freq *= ratio^(dt/T)
				phaseIncrement := phaseIncrementBase * freq
				phase += phaseIncrement
				value = g.amplitude * math32.Sin(phase)
				// Update frequency incrementally (avoid Pow in hot path)
				freq *= ratioPowerIncrement
			}
			// Wrap phase to [0, 2π) to maintain precision
			if phase >= twoPi {
				phase -= twoPi
			} else if phase < 0 {
				phase += twoPi
			}
			op(&dst[i], value)
			time += g.dt
		}
		g.time += float32(n) * g.dt
	} else {
		// Forward path: generate samples in normal time order
		fStart := g.f0
		fBase := g.f0
		ratio := g.f1 / g.f0
		lnRatio := math32.Log(ratio)
		useConstantFreq := lnRatio == 0

		var omega float32
		if useConstantFreq {
			omega = 2 * math32.Pi * fStart / g.sampleRate
		}

		phase := g.phase
		time := g.time

		// Pre-compute incremental frequency update for logarithmic chirp
		var freq float32
		var ratioPowerIncrement float32
		var phaseIncrementBase float32
		if !useConstantFreq {
			ratioPowerIncrement = math32.Pow(ratio, g.dt/T) // Pre-compute once
			freq = fBase * math32.Pow(ratio, time/T)        // Initial frequency
			phaseIncrementBase = 2 * math32.Pi * g.dt       // Pre-compute 2π*dt
		}

		for i := range n {
			var value float32
			if useConstantFreq {
				value = g.amplitude * math32.Sin(phase)
				phase += omega * g.dt
			} else {
				// Incremental frequency update: freq *= ratio^(dt/T)
				phaseIncrement := phaseIncrementBase * freq
				phase += phaseIncrement
				value = g.amplitude * math32.Sin(phase)
				// Update frequency incrementally (avoid Pow in hot path)
				freq *= ratioPowerIncrement
			}
			// Wrap phase to [0, 2π) to maintain precision
			if phase >= twoPi {
				phase -= twoPi
			} else if phase < 0 {
				phase += twoPi
			}
			op(&dst[i], value)
			time += g.dt
		}
		g.time = time
		g.phase = phase
	}

	return n
}

// Generate fills dst with logarithmic chirp samples
func (g *LogarithmicChirpGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds logarithmic chirp samples to dst (additive generation)
func (g *LogarithmicChirpGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}

// GenerateReverse fills dst with logarithmic chirp samples in reverse time order (for correlation)
// This generates the time-reversed chirp directly: generates f1->f0 which is equivalent to
// time-reversed f0->f1, avoiding the need to reverse the array
func (g *LogarithmicChirpGenerator) GenerateReverse(dst []float32) int {
	return g.GenerateWithOp(dst, true, func(d *float32, value float32) {
		*d = value
	})
}

// AddReverse adds logarithmic chirp samples in reverse time order to dst (additive generation)
func (g *LogarithmicChirpGenerator) AddReverse(dst []float32) int {
	return g.GenerateWithOp(dst, true, func(d *float32, value float32) {
		*d += value
	})
}

// Correlate computes correlation with reversed logarithmic chirp
// Generates reversed chirp directly without extra allocations
func (g *LogarithmicChirpGenerator) Correlate(dst, samples []float32) int {
	refLen := len(samples)
	resultLen := len(samples) + refLen - 1
	if len(dst) < resultLen {
		resultLen = len(dst)
		// Adjust refLen if dst is too small
		if resultLen < refLen {
			refLen = resultLen
		}
	}

	// Try to use dst as temporary buffer for reversed chirp
	var reversed []float32
	needsAlloc := len(dst) < resultLen+refLen
	if !needsAlloc {
		// Use end of dst as temporary buffer for reversed chirp
		reversed = dst[resultLen : resultLen+refLen]
	} else {
		// Minimum allocation needed - can't avoid this for the kernel
		reversed = make([]float32, refLen)
	}

	// Generate reversed logarithmic chirp directly (time-reversed f0->f1 = f1->f0 forward)
	revGen := NewLogarithmicChirpGenerator(g.sampleRate, g.f1, g.f0, g.amplitude)
	revGen.GenerateReverse(reversed)

	// Compute correlation manually: corr[i] = sum(samples[j] * reversed[i-j])
	nSamples := len(samples)
	nReversed := len(reversed)

	// Initialize result
	for i := range resultLen {
		dst[i] = 0
	}

	// Compute cross-correlation
	for i := range resultLen {
		sum := float32(0)
		for j := range nSamples {
			k := i - j
			if k >= 0 && k < nReversed {
				sum += samples[j] * reversed[k]
			}
		}
		dst[i] = sum
	}

	return resultLen
}
