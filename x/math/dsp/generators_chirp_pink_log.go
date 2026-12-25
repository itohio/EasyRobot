// The pink logarithmic chirp generator and its sweep helpers.

package dsp

import (
	"github.com/chewxy/math32"
)

// PinkLogarithmicChirpGenerator generates a logarithmic chirp signal with constant energy per frequency
// (pink noise spectrum: -6dB per octave). The amplitude envelope decreases as frequency increases
// to maintain constant energy per frequency bin.
type PinkLogarithmicChirpGenerator struct {
	sampleRate float32
	f0         float32 // start frequency
	f1         float32 // end frequency
	amplitude  float32
	time       float32
	dt         float32
	phase      float32
}

// NewPinkLogarithmicChirpGenerator creates a new pink logarithmic chirp generator
// The generated chirp has constant energy per frequency (pink noise spectrum)
func NewPinkLogarithmicChirpGenerator(sampleRate, f0, f1, amplitude float32) PinkLogarithmicChirpGenerator {
	dt := 1.0 / sampleRate
	return PinkLogarithmicChirpGenerator{
		sampleRate: sampleRate,
		f0:         f0,
		f1:         f1,
		amplitude:  amplitude,
		time:       0,
		dt:         dt,
		phase:      0,
	}
}

// pinkOctaveSlope is the log10 of the amplitude ratio per octave of the pink envelope: -6 dB per
// octave is a factor of 0.5, log10(0.5) = -0.301, rounded to -0.3.
const pinkOctaveSlope = -0.3

// GenerateWithOp generates a pink logarithmic chirp with constant energy per frequency
func (g *PinkLogarithmicChirpGenerator) GenerateWithOp(dst []float32, reverse bool, op GeneratorAssignOp) int {
	n := len(dst)
	if n == 0 {
		return 0
	}

	// The sweep takes as long as the buffer.
	T := float32(n) * g.dt
	if T <= 0 || g.f0 <= 0 || g.f1 <= 0 {
		return n
	}

	envelopeEnd, envelopeRate := pinkEnvelope(g.f0, g.f1, T)
	if reverse {
		g.generateReverse(dst, T, envelopeEnd, envelopeRate, op)
	} else {
		g.generateForward(dst, T, envelopeRate, op)
	}
	return n
}

// pinkEnvelope returns the envelope gain at the end of a sweep of duration T between f0 and f1
// (pink: pinkOctaveSlope per octave of the span) and the exponential rate that reaches it.
func pinkEnvelope(f0, f1, T float32) (end, rate float32) {
	fMin, fMax := f0, f1
	if fMin > fMax {
		fMin, fMax = fMax, fMin
	}
	logRatio := math32.Log(fMax / fMin)
	end = math32.Exp(pinkOctaveSlope * math32.Log(10) / math32.Log(2) * logRatio)
	return end, math32.Log(end) / T
}

// generateForward writes the sweep from f0 to f1 with the envelope rising to its end gain from
// where the previous call left time, and keeps the phase and time for the next call.
func (g *PinkLogarithmicChirpGenerator) generateForward(dst []float32, T, envelopeRate float32, op GeneratorAssignOp) {
	// envelope(t) = exp(t * rate); envelope(t+dt) = envelope(t) * exp(dt * rate)
	envelope := math32.Exp(g.time * envelopeRate)
	envelopeStep := math32.Exp(g.dt * envelopeRate)
	s := g.newLogSweep(g.f0, g.f1/g.f0, T, g.phase, g.time, envelope, envelopeStep).fill(dst, op)
	g.time = s.time
	g.phase = s.phase
}

// generateReverse writes the sweep from f1 down to f0 starting at zero phase, with the envelope
// falling from its end gain. It advances time by the buffer but leaves the phase alone.
func (g *PinkLogarithmicChirpGenerator) generateReverse(dst []float32, T, envelopeEnd, envelopeRate float32, op GeneratorAssignOp) {
	// envelope(t) = exp((T - t) * rate); envelope(t+dt) = envelope(t) * exp(-dt * rate)
	envelopeStep := math32.Exp(-g.dt * envelopeRate)
	g.newLogSweep(g.f1, g.f0/g.f1, T, 0, 0, envelopeEnd, envelopeStep).fill(dst, op)
	g.time += float32(len(dst)) * g.dt
}

// logSweep is the running state of a logarithmic sweep over one buffer: phase and time, the
// envelope, and the frequency, each advanced by a constant factor or step per sample.
type logSweep struct {
	amplitude    float32
	dt           float32
	phase        float32
	time         float32
	envelope     float32
	envelopeStep float32 // factor per sample
	constant     bool    // ratio 1: the frequency does not change
	omega        float32 // constant: phase step numerator
	freq         float32 // frequency now
	freqStep     float32 // factor per sample
	phaseStep    float32 // 2*pi*dt
}

// newLogSweep starts a sweep at fBase that multiplies its frequency by ratio over T seconds, at
// the given phase, time and envelope.
func (g *PinkLogarithmicChirpGenerator) newLogSweep(fBase, ratio, T, phase, time, envelope, envelopeStep float32) logSweep {
	s := logSweep{
		amplitude:    g.amplitude,
		dt:           g.dt,
		phase:        phase,
		time:         time,
		envelope:     envelope,
		envelopeStep: envelopeStep,
		constant:     math32.Log(ratio) == 0,
	}
	if s.constant {
		s.omega = 2 * math32.Pi * fBase / g.sampleRate
	} else {
		s.freqStep = math32.Pow(ratio, g.dt/T)
		s.freq = fBase * math32.Pow(ratio, time/T)
		s.phaseStep = 2 * math32.Pi * g.dt
	}
	return s
}

// fill writes one sample per element of dst through op and returns the sweep advanced past them.
func (s logSweep) fill(dst []float32, op GeneratorAssignOp) logSweep {
	for i := range dst {
		var value float32
		if s.constant {
			value = s.amplitude * math32.Sin(s.phase) * s.envelope
			s.phase += s.omega * s.dt
		} else {
			// The frequency is updated by a factor, which avoids Pow in the hot path.
			phaseIncrement := s.phaseStep * s.freq
			s.phase += phaseIncrement
			value = s.amplitude * math32.Sin(s.phase) * s.envelope
			s.freq *= s.freqStep
		}
		s.phase = wrapPhase(s.phase)
		op(&dst[i], value)
		s.time += s.dt
		s.envelope *= s.envelopeStep
	}
	return s
}

// wrapPhase wraps a phase that has advanced by less than a turn back into [0, 2*pi), keeping
// float32 precision.
func wrapPhase(phase float32) float32 {
	twoPi := 2 * math32.Pi
	if phase >= twoPi {
		phase -= twoPi
	} else if phase < 0 {
		phase += twoPi
	}
	return phase
}

// Generate fills dst with pink logarithmic chirp samples
func (g *PinkLogarithmicChirpGenerator) Generate(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d = value
	})
}

// Add adds pink logarithmic chirp samples to dst
func (g *PinkLogarithmicChirpGenerator) Add(dst []float32) int {
	return g.GenerateWithOp(dst, false, func(d *float32, value float32) {
		*d += value
	})
}
