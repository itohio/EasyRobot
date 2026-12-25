package agc

import (
	"math"
	"testing"
)

// stepGain feeds a constant level of 0.5 to a filter with target 1 (so the gain is pulled from 1 towards 2) and returns the
// gain after n samples.
func stepGain(f *Filter, n int) float32 {
	for i := 0; i < n; i++ {
		f.Process(0.5)
	}
	return f.gain
}

// TimeConst is in seconds: the gain covers 1 - 1/e of the way to its target after TimeConst seconds, whatever the sample rate.
// The old SetSampleRate made alpha = TimeConst*fs, which is 1 (no smoothing at all) for any TimeConst of a sample or more.
func TestStepResponseReachesTheTimeConstant(t *testing.T) {
	defer deadline(t)()
	for _, fs := range []float32{1000, 8000} {
		for _, tau := range []float32{0.01, 0.1, 1} {
			f := New(1, tau)
			f.SetSampleRate(fs)
			n := int(math.Round(float64(tau * fs)))
			got := float64(stepGain(f, n)-1) / 1 // the step is 1 -> 2
			if got < 0.632-0.01 || got > 0.632+0.01 {
				t.Errorf("tau %g s at %g Hz: %.1f %% of the step after %d samples, want 63.2 +- 1 %%", tau, fs, 100*got, n)
			}
			// and it does not get there at once: one sample covers a small part of a long constant
			g := New(1, tau)
			g.SetSampleRate(fs)
			if one := float64(stepGain(g, 1) - 1); one > 1.5/float64(tau*fs) {
				t.Errorf("tau %g s at %g Hz: one sample covers %.3f of the step, want about 1/%g", tau, fs, one, tau*fs)
			}
		}
	}
}

// A time constant under one sample is instant: the gain is the desired one after a single sample, so is a zero or negative one.
func TestTimeConstantUnderOneSampleIsInstant(t *testing.T) {
	defer deadline(t)()
	const fs = 1000
	for _, tau := range []float32{0.0009, 0.0005, 1e-6, 0, -1} {
		f := New(1, tau)
		f.SetSampleRate(fs)
		if got := stepGain(f, 1); got != 2 {
			t.Errorf("tau %g s at %d Hz: gain %v after one sample, want 2 (instant)", tau, fs, got)
		}
	}
}

// Without a sample rate there is no time constant in samples: the filter is instant until SetSampleRate says otherwise.
func TestFilterIsInstantUntilTheSampleRateIsSet(t *testing.T) {
	defer deadline(t)()
	f := New(1, 0.5)
	if got := stepGain(f, 1); got != 2 {
		t.Errorf("gain %v after one sample before SetSampleRate, want 2", got)
	}
}
