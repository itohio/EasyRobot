package dsp

import (
	"github.com/chewxy/math32"
)

// ChirpGenerator generates a linear chirp signal (frequency sweep)
type ChirpGenerator struct {
	sampleRate float32
	f0         float32 // start frequency
	f1         float32 // end frequency
	amplitude  float32
	time       float32
	dt         float32
	k          float32 // frequency sweep rate
}

// NewChirpGenerator creates a new linear chirp generator
func NewChirpGenerator(sampleRate, f0, f1, amplitude float32) ChirpGenerator {
	dt := 1.0 / sampleRate
	// For linear chirp: f(t) = f0 + k*t, where k = (f1-f0)/T
	// We'll use time as the sweep parameter
	return ChirpGenerator{
		sampleRate: sampleRate,
		f0:         f0,
		f1:         f1,
		amplitude:  amplitude,
		time:       0,
		dt:         dt,
		k:          0, // Will be set when duration is known or computed on-the-fly
	}
}

// GenerateWithOp is the common generation function that takes a binary operation closure and reverse flag
// For reverse: generates f1->f0 chirp (time-reversed version of f0->f1)
func (g *ChirpGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination: prove to compiler that dst has at least n elements
	_ = dst[n-1]
	dst = dst[:n]

	T := float32(n) * g.dt
	twoPi := 2 * math32.Pi

	if reverse {
		// Reverse path: generate samples in reverse time order
		// For correlation, we need the time-reversed chirp
		// Time-reversed f0->f1 is equivalent to forward f1->f0
		fStart := g.f1
		var k float32
		if T > 0 {
			k = (g.f0 - g.f1) / T // Reverse sweep rate
		}
		time := float32(0)
		// Pre-compute phase increment components
		phaseRate := twoPi * fStart
		phaseAccel := twoPi * 0.5 * k
		phase := phaseRate*time + phaseAccel*time*time
		// Pre-compute incremental phase update components
		// phase(t+dt) = phase(t) + 2π*dt*(fStart + k*t) + 2π*0.5*k*dt²
		// = phase(t) + phaseRate*dt + 2π*k*t*dt + phaseAccel*dt²
		// But we can simplify: phase += phaseRate*dt + 2π*k*t*dt + phaseAccel*dt²
		// Since k*t changes, we track it incrementally: k*t += k*dt
		dt := g.dt
		phaseIncrementBase := phaseRate * dt
		phaseIncrementAccel := twoPi * k * dt * dt // k*dt² term
		kt := float32(0)                           // k*t, incremented by k*dt each iteration

		for i := range n {
			value := g.amplitude * math32.Sin(phase)
			op(&dst[i], value)
			// Incremental phase update: phase += 2π*dt*(fStart + k*t) + 2π*0.5*k*dt²
			// = phaseRate*dt + 2π*k*t*dt + phaseAccel*dt²
			phase += phaseIncrementBase + twoPi*kt*dt + phaseIncrementAccel
			// Wrap phase to [0, 2π) to maintain precision
			if phase >= twoPi {
				phase -= twoPi
			} else if phase < 0 {
				phase += twoPi
			}
			kt += k * dt
			time += dt
		}
		g.time += float32(n) * dt
	} else {
		// Forward path: generate samples in normal time order
		fStart := g.f0
		if T > 0 {
			g.k = (g.f1 - g.f0) / T
		}
		k := g.k
		time := g.time
		// Pre-compute phase increment components
		phaseRate := twoPi * fStart
		phaseAccel := twoPi * 0.5 * k
		phase := phaseRate*time + phaseAccel*time*time
		// Pre-compute incremental phase update components
		dt := g.dt
		phaseIncrementBase := phaseRate * dt
		phaseIncrementAccel := twoPi * k * dt * dt // k*dt² term
		kt := k * time                             // k*t, incremented by k*dt each iteration

		for i := range n {
			value := g.amplitude * math32.Sin(phase)
			op(&dst[i], value)
			// Incremental phase update: phase += 2π*dt*(fStart + k*t) + 2π*0.5*k*dt²
			// = phaseRate*dt + 2π*k*t*dt + phaseAccel*dt²
			phase += phaseIncrementBase + twoPi*kt*dt + phaseIncrementAccel
			// Wrap phase to [0, 2π) to maintain precision
			if phase >= twoPi {
				phase -= twoPi
			} else if phase < 0 {
				phase += twoPi
			}
			kt += k * dt
			time += dt
		}
		g.time = time
	}

	return n
}

// Generate fills dst with chirp samples and returns the number of samples filled
func (g *ChirpGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds chirp samples to dst (additive generation)
func (g *ChirpGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}

// GenerateReverse fills dst with chirp samples in reverse time order (for correlation)
// This generates the time-reversed chirp directly: generates f1->f0 which is equivalent to
// time-reversed f0->f1, avoiding the need to reverse the array
func (g *ChirpGenerator) GenerateReverse(dst []float32) int {
	return g.GenerateWithOp(dst, true, func(d *float32, value float32) {
		*d = value
	})
}

// AddReverse adds chirp samples in reverse time order to dst (additive generation)
func (g *ChirpGenerator) AddReverse(dst []float32) int {
	return g.GenerateWithOp(dst, true, func(d *float32, value float32) {
		*d += value
	})
}

// Correlate computes correlation with the provided samples using reversed chirp
// Generates reversed chirp directly without extra allocations
func (g *ChirpGenerator) Correlate(dst, samples []float32) int {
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
		reversed = dst[resultLen : resultLen+refLen]
	} else {
		// Stack array for small buffers, heap for large
		if refLen <= 64 {
			var buf [64]float32
			reversed = buf[:refLen]
		} else {
			reversed = make([]float32, refLen)
		}
	}

	// Generate reversed chirp directly (time-reversed f0->f1 = f1->f0 forward)
	revGen := NewChirpGenerator(g.sampleRate, g.f1, g.f0, g.amplitude)
	revGen.GenerateReverse(reversed)

	// Compute correlation manually: corr[i] = sum(samples[j] * reversed[i-j])
	// Convolve1D doesn't work for correlation (output size is N+M-1, not N-M+1)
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
