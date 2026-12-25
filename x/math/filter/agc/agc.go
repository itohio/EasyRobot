package agc

import (
	"math"
)

// Filter implements automatic gain control: it pulls its gain, within 0.1 to 10, towards targetLevel/|sample| with a smoothing
// that has a time constant of timeConst seconds. Samples under 0.0001 in magnitude do not move the gain.
type Filter struct {
	gain        float32
	targetLevel float32
	timeConst   float32 // seconds
	alpha       float32 // per-sample smoothing: 1 - exp(-1/(timeConst*sampleRate)), 1 (instant) until SetSampleRate
}

// New creates a new AGC filter that holds samples at targetLevel. timeConst is in seconds: after a step in the level the
// gain covers 1 - 1/e (63.2 %) of the way to its new value timeConst seconds later. The filter is instant (no smoothing) until
// SetSampleRate gives the rate the samples arrive at.
func New(targetLevel, timeConst float32) *Filter {
	return &Filter{
		gain:        1.0,
		targetLevel: targetLevel,
		timeConst:   timeConst,
		alpha:       1,
	}
}

// SetSampleRate sets the rate, in Hz, at which Process is called, and with it the per-sample smoothing alpha = 1 -
// exp(-1/(timeConst*sampleRate)). A time constant under one sample (timeConst*sampleRate < 1), a zero or negative one, or a
// sample rate that is not positive is instant: alpha 1, the gain follows the level at the next sample.
func (f *Filter) SetSampleRate(sampleRate float32) {
	samples := f.timeConst * sampleRate // the time constant in samples
	if !(samples >= 1) {
		f.alpha = 1
		return
	}
	f.alpha = float32(1 - math.Exp(-1/float64(samples)))
}

// Process processes a sample with AGC
func (f *Filter) Process(sample float32) float32 {
	// Measure signal level
	level := float32(math.Abs(float64(sample)))

	// Update gain to reach target level
	if level > 0.0001 {
		desiredGain := f.targetLevel / level
		f.gain = f.gain*(1.0-f.alpha) + desiredGain*f.alpha

		// Limit gain range
		if f.gain > 10.0 {
			f.gain = 10.0
		} else if f.gain < 0.1 {
			f.gain = 0.1
		}
	}

	return sample * f.gain
}

// Reset resets AGC state
func (f *Filter) Reset() {
	f.gain = 1.0
}
