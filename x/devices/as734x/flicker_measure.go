package as734x

import (
	"errors"
	"time"
)

// MeasureFlickerFrequency measures the actual flicker frequency by sampling
// the sensor over time and analyzing the signal. This provides more accurate
// frequency measurement than the built-in flicker detection which only detects
// common AC line frequencies (100Hz/120Hz).
//
// Parameters:
//   - duration: How long to sample (typically 100-500ms for 50-120Hz flicker)
//   - sampleRate: Target samples per second (higher = more accurate but slower)
//
// Returns the measured frequency in Hz, or 0 if no flicker detected.
func (d *Device) MeasureFlickerFrequency(duration time.Duration, sampleRate int) (float32, error) {
	if d.variant == VariantUnknown {
		return 0, errUnknownDevice
	}

	// Calculate sample interval
	if sampleRate <= 0 {
		return 0, errors.New("as734x: sample rate must be positive")
	}
	interval := time.Second / time.Duration(sampleRate)
	numSamples := int(duration / interval)
	if numSamples < 10 {
		return 0, errors.New("as734x: duration too short for frequency measurement")
	}

	// Sample the clear channel
	samples := make([]uint16, numSamples)
	startTime := time.Now()

	for i := 0; i < numSamples; i++ {
		// Read a quick measurement
		measurement, err := d.Read()
		if err != nil {
			return 0, err
		}

		// Get clear channel value
		// AS7341: clear is at index 8 (10 channels total)
		// AS7343: clear is typically at index 0 (18 channels total)
		var clearValue uint16
		if d.variant == VariantAS7341 {
			if len(measurement.Channels) > 8 {
				clearValue = measurement.Channels[8] // Clear channel
			} else {
				// Fallback: use first available channel
				if len(measurement.Channels) > 0 {
					clearValue = measurement.Channels[0]
				}
			}
		} else if d.variant == VariantAS7343 {
			if len(measurement.Channels) > 0 {
				// AS7343: channel 0 is typically the clear/broadband channel
				clearValue = measurement.Channels[0]
			}
		}

		samples[i] = clearValue

		// Wait for next sample, accounting for measurement time
		elapsed := time.Since(startTime)
		nextSampleTime := time.Duration(i+1) * interval
		if elapsed < nextSampleTime {
			time.Sleep(nextSampleTime - elapsed)
		}
	}

	// Calculate frequency using zero-crossing detection
	frequency := calculateFrequency(samples, interval)
	return frequency, nil
}

// Limits of calculateFrequency.
const (
	// minModulation is the smallest swing (largest minus smallest sample) that counts as a flickering
	// signal, as a fraction of the mean: below it the samples are noise on a steady light. 4 % is the
	// dead band of +-2 % of the mean the first version of the detector had.
	minModulation = 0.04
	// hysteresisDivisor sets the Schmitt trigger: the signal is high once it is above the mean plus
	// swing/hysteresisDivisor and low once it is below the mean minus that. A sixth of the swing keeps
	// the band wide enough to ignore noise of a tenth of the amplitude (the tests use +-200 on 1000) and
	// narrow enough that a sine crosses both thresholds with samples to spare.
	hysteresisDivisor = 6
	// minFlickerHz and maxFlickerHz bound the frequencies that are reported; anything else gives 0.
	minFlickerHz = 10
	maxFlickerHz = 2000
)

// calculateFrequency returns the frequency in Hz of the periodic signal in samples, taken every interval,
// or 0 when there is none: fewer than 4 samples, a swing under minModulation of the mean, fewer than two
// rising edges (no complete period), or a result outside minFlickerHz..maxFlickerHz.
//
// The signal is high or low by a Schmitt trigger around the mean, switching at mean +- swing/hysteresisDivisor
// (swing is the largest sample minus the smallest), so noise inside the band does not count. Each
// low-to-high change is one cycle (counting both edges would read twice the frequency). The frequency is the
// number of periods between the first and the last of them, divided by the time between them.
//
// Resolution: the instants of the first and last rising edge are known to one sample, so the error is at
// most one sample over the span between them, a relative 1 / (samples between the edges). Measured on clean
// sines over every phase (steps of 0.01 rad), the worst error at 50, 100 and 120 Hz is: 0, 0 and 0.44 Hz
// for 200 samples every 1 ms (MeasureFlickerFrequencyQuick); 0.13, 0.22 and 0.42 Hz for 256 samples every
// 0.998 ms (an 8-bit FIFO); 0.40, 0.70 and 0.93 Hz for 128 samples every 0.998 ms (a 16-bit FIFO).
func calculateFrequency(samples []uint16, interval time.Duration) float32 {
	if len(samples) < 4 || interval <= 0 {
		return 0
	}
	lowest, highest := samples[0], samples[0]
	var sum uint32
	for _, s := range samples {
		sum += uint32(s)
		lowest = min(lowest, s)
		highest = max(highest, s)
	}
	mean := float32(sum) / float32(len(samples))
	swing := float32(highest - lowest)
	if swing == 0 || swing < mean*minModulation {
		return 0
	}
	band := swing / hysteresisDivisor
	upper, lower := mean+band, mean-band

	const (
		unknown = iota
		low
		high
	)
	state := unknown
	rises, first, last := 0, 0, 0
	for i, s := range samples {
		v := float32(s)
		switch {
		case v > upper:
			if state == low {
				if rises == 0 {
					first = i
				}
				last = i
				rises++
			}
			state = high
		case v < lower:
			state = low
		}
	}
	if rises < 2 {
		return 0
	}
	frequencyHz := float32(rises-1) * float32(time.Second) / (float32(last-first) * float32(interval))
	if frequencyHz < minFlickerHz || frequencyHz > maxFlickerHz {
		return 0
	}
	return frequencyHz
}

// MeasureFlickerFrequencyQuick is a convenience method that uses reasonable defaults
// for measuring flicker frequency (200ms duration, 1000 samples/sec).
func (d *Device) MeasureFlickerFrequencyQuick() (float32, error) {
	return d.MeasureFlickerFrequency(200*time.Millisecond, 1000)
}
