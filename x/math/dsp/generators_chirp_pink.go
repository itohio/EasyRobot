// The pink (1/f-weighted) linear chirp generator.

package dsp

import (
	"github.com/chewxy/math32"
)

// PinkChirpGenerator generates a linear chirp signal with constant energy per frequency
// (pink noise spectrum: -6dB per octave). The amplitude envelope decreases as frequency increases
// to maintain constant energy per frequency bin.
type PinkChirpGenerator struct {
	sampleRate float32
	f0         float32 // start frequency
	f1         float32 // end frequency
	amplitude  float32
	time       float32
	dt         float32
	k          float32 // frequency sweep rate
}

// NewPinkChirpGenerator creates a new pink linear chirp generator
// The generated chirp has constant energy per frequency (pink noise spectrum)
func NewPinkChirpGenerator(sampleRate, f0, f1, amplitude float32) PinkChirpGenerator {
	dt := 1.0 / sampleRate
	return PinkChirpGenerator{
		sampleRate: sampleRate,
		f0:         f0,
		f1:         f1,
		amplitude:  amplitude,
		time:       0,
		dt:         dt,
		k:          0, // Will be set when duration is known
	}
}

// GenerateWithOp generates a pink chirp with constant energy per frequency
func (g *PinkChirpGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// Bounds check elimination
	_ = dst[n-1]
	dst = dst[:n]

	T := float32(n) * g.dt
	twoPi := 2 * math32.Pi

	// Compute pink noise envelope parameters
	// Kend = 10^((-6 * log2(f_max/f_min)) / 20.0)
	// K = log(Kend) / T
	fMin := g.f0
	fMax := g.f1
	if fMin > fMax {
		fMin, fMax = fMax, fMin
	}
	if fMin <= 0 || fMax <= 0 {
		return n
	}

	// Compute Kend: 10^((-6 * log2(fMax/fMin)) / 20.0)
	// = 10^(-0.3 * log2(fMax/fMin))
	// = 10^(-0.3 * log(fMax/fMin) / log(2))
	// = exp(-0.3 * log(fMax/fMin) / log(2) * ln(10))
	// = exp(-0.3 * ln(10) / ln(2) * log(fMax/fMin))
	// = exp(-0.3 * 2.302585 / 0.693147 * log(fMax/fMin))
	// = exp(-0.996578 * log(fMax/fMin))
	// = (fMax/fMin)^(-0.996578)
	// For float32, we use math32.Log and math32.Exp
	logRatio := math32.Log(fMax / fMin)
	Kend := math32.Exp(-0.3 * math32.Log(10) / math32.Log(2) * logRatio)

	var K float32
	if T > 0 {
		K = math32.Log(Kend) / T
	}

	if reverse {
		// Reverse path: generate samples in reverse time order
		fStart := g.f1
		var k float32
		if T > 0 {
			k = (g.f0 - g.f1) / T
		}
		time := float32(0)
		phaseRate := twoPi * fStart
		phaseAccel := twoPi * 0.5 * k
		phase := phaseRate*time + phaseAccel*time*time
		dt := g.dt
		phaseIncrementBase := phaseRate * dt
		phaseIncrementAccel := twoPi * k * dt * dt
		kt := float32(0)
		// For reverse, envelope starts at Kend and decreases
		// envelope(t) = exp((T - t) * K)
		// envelope(t+dt) = exp((T - t - dt) * K) = envelope(t) * exp(-dt * K)
		envelope := Kend
		envelopeDecrement := math32.Exp(-dt * K) // Pre-compute decrement factor

		for i := range n {
			value := g.amplitude * math32.Sin(phase) * envelope
			op(&dst[i], value)
			phase += phaseIncrementBase + twoPi*kt*dt + phaseIncrementAccel
			// Wrap phase to [0, 2π) to maintain precision
			if phase >= twoPi {
				phase -= twoPi
			} else if phase < 0 {
				phase += twoPi
			}
			kt += k * dt
			time += dt
			// Incremental envelope update
			envelope *= envelopeDecrement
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
		phaseRate := twoPi * fStart
		phaseAccel := twoPi * 0.5 * k
		phase := phaseRate*time + phaseAccel*time*time
		dt := g.dt
		phaseIncrementBase := phaseRate * dt
		phaseIncrementAccel := twoPi * k * dt * dt
		kt := k * time
		// Envelope starts at exp(time * K) and increases incrementally
		// envelope(t+dt) = exp((t+dt) * K) = exp(t*K) * exp(dt*K) = envelope(t) * exp(dt*K)
		envelope := math32.Exp(time * K)
		envelopeIncrement := math32.Exp(dt * K) // Pre-compute increment factor

		for i := range n {
			value := g.amplitude * math32.Sin(phase) * envelope
			op(&dst[i], value)
			phase += phaseIncrementBase + twoPi*kt*dt + phaseIncrementAccel
			// Wrap phase to [0, 2π) to maintain precision
			if phase >= twoPi {
				phase -= twoPi
			} else if phase < 0 {
				phase += twoPi
			}
			kt += k * dt
			time += dt
			// Incremental envelope update
			envelope *= envelopeIncrement
		}
		g.time = time
	}

	return n
}

// Generate fills dst with pink chirp samples
func (g *PinkChirpGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds pink chirp samples to dst
func (g *PinkChirpGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}
