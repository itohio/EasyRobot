package internal

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
)

var _ Processor = (*AFC)(nil)

// AFC implements Automatic Frequency Control for tracking slow frequency drift.
// It is a second-order frequency-locked loop that runs once per input sample: the error is the phase advance between consecutive CORRECTED samples
// (what offset is left after the correction), the integrator holds the offset estimate, and the correction is applied at the estimate plus the proportional term.
// Its gains are normalised by the sample rate, because that is the rate at which the loop updates.
type AFC struct {
	symbolRate float32 // Symbol rate in Hz
	sampleRate float32 // Sample rate in Hz

	// Loop parameters
	kp           float32 // Proportional gain
	ki           float32 // Integral gain
	dampingRatio float32

	// Frequency tracking state
	estimatedOffset float32   // Estimated frequency offset in Hz: the integrator of the loop
	prev            complex64 // Previous corrected sample, whose phase advance to the next one is the residual offset
	havePrev        bool

	// Phase accumulator for correction
	phaseAccumulator float32
	phaseIncrement   float32
	sin              float32
	cos              float32

	batchSize int // Batch size for processing
}

// NewAFC creates a new Automatic Frequency Control processor.
// symbolRate: symbol rate in Hz
// sampleRate: sample rate in Hz
// loopBandwidth: natural frequency of the loop in Hz (typical: 0.0001 to 0.001 * sampleRate); gains are omegaN = 2π*loopBandwidth/sampleRate per sample
// dampingRatio: damping ratio (typical: 0.707)
func NewAFC(symbolRate, sampleRate, loopBandwidth, dampingRatio float32) AFC {
	return NewAFCWithBatchSize(symbolRate, sampleRate, loopBandwidth, dampingRatio, 16)
}

// NewAFCWithBatchSize creates a new AFC processor with custom batch size.
func NewAFCWithBatchSize(symbolRate, sampleRate, loopBandwidth, dampingRatio float32, batchSize int) AFC {
	if dampingRatio <= 0 {
		dampingRatio = 0.707
	}
	if loopBandwidth <= 0 {
		loopBandwidth = sampleRate * 0.0001
	}
	if batchSize <= 0 {
		batchSize = 16
	}

	// Calculate gains for slow tracking
	omegaN := 2 * math32.Pi * loopBandwidth / sampleRate
	kp := 2 * dampingRatio * omegaN
	ki := omegaN * omegaN

	phaseIncrement := 2 * math32.Pi * 0 / sampleRate // Start at 0 offset

	afc := AFC{
		symbolRate:     symbolRate,
		sampleRate:     sampleRate,
		kp:             kp,
		ki:             ki,
		dampingRatio:   dampingRatio,
		phaseIncrement: phaseIncrement,
		cos:            1.0,
		batchSize:      batchSize,
	}
	afc.updateTrig()
	return afc
}

// updateTrig updates cached sin/cos values.
func (a *AFC) updateTrig() {
	a.sin, a.cos = math32.Sincos(a.phaseAccumulator)
}

// Process implements Processor.
// Corrects the frequency offset and tracks what is left of it.
func (a *AFC) Process(dst buffer.Writer[complex64], src buffer.Reader[complex64]) int {
	return processInPlace(dst, src, a.batchSize, func(items []complex64) {
		for idx := range items {
			sample := items[idx]
			iVal := float32(real(sample))
			qVal := float32(imag(sample))

			// Apply the frequency correction: derotate by the phase accumulated so far
			iCorrected := iVal*a.cos + qVal*a.sin
			qCorrected := -iVal*a.sin + qVal*a.cos
			corrected := complex64(complex(iCorrected, qCorrected))
			items[idx] = corrected

			// The phase advance from the previous corrected sample to this one is the offset that is left, in rad per sample
			if a.havePrev {
				residual := math32.Atan2(
					qCorrected*float32(real(a.prev))-iCorrected*float32(imag(a.prev)),
					iCorrected*float32(real(a.prev))+qCorrected*float32(imag(a.prev)))
				if !math32.IsNaN(residual) { // a NaN sample is no measurement: it must not poison the integrator for every sample after it
					a.estimatedOffset += a.ki * residual * a.sampleRate / (2 * math32.Pi)
					a.phaseIncrement = 2*math32.Pi*a.estimatedOffset/a.sampleRate + a.kp*residual
				}
			}
			a.prev = corrected
			a.havePrev = true

			// Advance the correction
			a.phaseAccumulator = wrapPi(a.phaseAccumulator + a.phaseIncrement)
			a.updateTrig()
		}
	})
}

// Reset clears the internal state.
func (a *AFC) Reset() {
	a.phaseAccumulator = 0
	a.estimatedOffset = 0
	a.phaseIncrement = 0
	a.prev = 0
	a.havePrev = false
	a.updateTrig()
}

// EstimatedOffset returns the estimated frequency offset in Hz.
func (a *AFC) EstimatedOffset() float32 {
	return a.estimatedOffset
}

// SetLoopBandwidth updates the loop bandwidth and recalculates gains.
func (a *AFC) SetLoopBandwidth(loopBandwidth, dampingRatio float32) {
	if dampingRatio <= 0 {
		dampingRatio = 0.707
	}
	if loopBandwidth <= 0 {
		loopBandwidth = a.sampleRate * 0.0001
	}

	omegaN := 2 * math32.Pi * loopBandwidth / a.sampleRate
	a.kp = 2 * dampingRatio * omegaN
	a.ki = omegaN * omegaN
	a.dampingRatio = dampingRatio
}

// SetEstimatedOffset sets the initial frequency offset estimate.
func (a *AFC) SetEstimatedOffset(offsetHz float32) {
	a.estimatedOffset = offsetHz
	a.phaseIncrement = 2 * math32.Pi * offsetHz / a.sampleRate
}


