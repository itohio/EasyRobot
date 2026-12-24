package mpsk

import (
	"io"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
	"github.com/itohio/EasyRobot/x/math/filter/agc"
	"github.com/itohio/EasyRobot/x/math/filter/pll"
)

var (
	_ chain.Processor[byte, float32] = (*Demodulator)(nil)
	_ modulation.Receiver            = (*Demodulator)(nil)
)

// Demodulator converts complex baseband samples back to M-PSK symbols.
type Demodulator struct {
	cfg   Config
	table constellationTable

	fifo     []float32
	buffered int
	readBuf  []float32

	active          bool
	preambleCount   int
	preambleErrors  int
	silenceCount    int
	pllLocked       bool    // Track if PLL has converged
	phaseErrorSum   float32 // Sum of recent phase errors for lock validation
	phaseErrorCount int     // Count of phase errors for averaging

	pllLoop                *pll.Loop
	agc                    *agc.Filter
	loopBandwidthAcq       float32
	loopBandwidthTrack     float32
	loopDamping            float32
	usingTrackingBandwidth bool
	targetSNR              float32 // Target SNR for threshold calculation

	// Statistics tracking for Receiver interface
	totalSamplesProcessed int
	transmissionStartIdx  int
	transmissionEndIdx    int
	preambleStartIdx      int
	packetStartIdx        int
	lockAcquiredIdx       int
	lockLostIdx           int
	lockCount             int
	unlockCount           int

	// Error statistics
	phaseErrorSumSq         float32
	phaseErrorMin           float32
	phaseErrorMax           float32
	constellationErrorSum   float32
	constellationErrorCount int
	constellationErrorMin   float32
	constellationErrorMax   float32
	constellationErrorSumSq float32

	// Signal strength tracking
	signalStrengthSum    float32
	signalStrengthCount  int
	silenceStrengthSum   float32
	silenceStrengthCount int

	tmpSymbol [1]byte
}

// NewDemodulator builds a streaming demodulator instance.
func NewDemodulator(cfg Config) (*Demodulator, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	symbolSamples := cfg.SamplesPerSymbol * 2
	// Use optimal PLL parameters based on target SNR (25dB) and preamble length
	// Acquisition bandwidth is wider for faster convergence during preamble
	// Tracking bandwidth is narrower for better noise filtering during payload
	targetSNR := float32(25.0) // Target 25dB SNR operation
	acqBw := cfg.OptimalAcquisitionBandwidth(targetSNR)
	trackBw := cfg.OptimalTrackingBandwidth(targetSNR)
	loopBw := acqBw // Start with acquisition bandwidth
	damping := cfg.OptimalLoopDamping(targetSNR)
	agcFilter := agc.New(1.0, 0.001)
	agcFilter.SetSampleRate(cfg.SymbolRate())
	d := &Demodulator{
		cfg:                    cfg,
		table:                  newConstellationTable(cfg),
		fifo:                   make([]float32, symbolSamples*2),
		pllLoop:                pll.NewFromLoopBandwidth(loopBw, cfg.SymbolRate(), damping),
		agc:                    agcFilter,
		loopBandwidthAcq:       acqBw,
		loopBandwidthTrack:     trackBw,
		loopDamping:            damping,
		usingTrackingBandwidth: false,
		targetSNR:              targetSNR,
		pllLocked:              cfg.PreambleLength == 0, // No preamble means start locked
	}
	return d, nil
}

// Process implements chain.Processor.
func (d *Demodulator) Process(dst buffer.Writer[byte], src buffer.Reader[float32]) int {
	if dst == nil {
		return d.estimateBytes(src)
	}
	bitsWriter, ok := dst.(buffer.BitsWriter)
	if !ok || bitsWriter == nil {
		return 0
	}
	if bitsWriter.BitsLength() != d.cfg.BitsPerSymbol {
		return 0
	}

	totalBytes := 0
	sourceDone := false
	symbolSamples := d.cfg.SamplesPerSymbol * 2

	for {
		for d.buffered < symbolSamples && !sourceDone {
			needed := symbolSamples - d.buffered
			if len(d.readBuf) < needed {
				d.readBuf = make([]float32, needed)
			}
			n, err := src.Read(d.readBuf[:needed])
			if n > 0 {
				copy(d.fifo[d.buffered:], d.readBuf[:n])
				d.buffered += n
			}
			if err == io.EOF {
				sourceDone = true
			}
			if err != nil && err != io.EOF {
				sourceDone = true
			}
		}

		if d.buffered < symbolSamples {
			break
		}

		// Track total samples processed (always, even if decode fails)
		d.totalSamplesProcessed += symbolSamples

		symbol := d.decodeSymbol(d.fifo[:symbolSamples])
		if symbol >= 0 {
			d.tmpSymbol[0] = byte(symbol)
			writtenBits, _ := bitsWriter.Write(d.tmpSymbol[:])
			if writtenBits == 0 {
				break
			}
			totalBytes += writtenBits / d.cfg.BitsPerSymbol
		}

		// Advance buffer by one symbol period
		// Copy remaining samples (from symbolSamples to end) to beginning
		remaining := d.buffered - symbolSamples
		if remaining > 0 {
			copy(d.fifo, d.fifo[symbolSamples:d.buffered])
		}
		d.buffered = remaining
	}

	return totalBytes
}

// decodeSymbol processes one symbol window of interleaved IQ samples and returns the payload symbol it carries, or -1 if it carries none: silence,
// a preamble symbol, or a payload symbol that cannot be decoded yet. Each stage is a step of its own: the energy gate, the matched-filter integration,
// the amplitude normalization, then the preamble tracking or the payload decision.
func (d *Demodulator) decodeSymbol(samples []float32) int {
	if len(samples) == 0 {
		return -1
	}
	if !d.windowHasSignal(symbolEnergy(samples)) {
		return -1
	}
	i, q := d.integrateSymbol(samples)
	i, q = d.normalizeAmplitude(i, q)
	if d.inPreamble() {
		d.trackPreamble(i, q)
		return -1
	}
	if !d.payloadReady() {
		return -1
	}
	return d.decodePayload(i, q)
}

// Energy gate: the window's mean power is compared with the power a signal at the target SNR would have.
const (
	// coarseEnergyScale scales the target-SNR power into the level below which an idle receiver does not look at the window at all.
	coarseEnergyScale = 0.1
	// preambleEnergyScale scales it into the lower level used once a preamble has started, so that a weak signal that has been seen is not lost.
	preambleEnergyScale = 0.5
)

// windowHasSignal decides whether a symbol window carries signal. For silence it returns false, after counting it; for signal it returns true, after
// recording its power and marking the transmission active. An active transmission is never cut by a quiet window: the loops may still recover it.
func (d *Demodulator) windowHasSignal(energy float32) bool {
	if !d.active {
		base := d.cfg.EnergyThresholdForSNR(d.targetSNR)
		if energy < base*coarseEnergyScale {
			d.recordSilenceStrength(energy)
			return false
		}
		if energy < d.acquisitionThreshold(base) {
			d.countSilence(energy)
			return false
		}
	}
	d.markSignal(energy)
	return true
}

// acquisitionThreshold returns the power a window needs to start or continue a transmission that is not active yet, given the target-SNR power.
func (d *Demodulator) acquisitionThreshold(base float32) float32 {
	if d.preambleCount > 0 {
		return base * preambleEnergyScale
	}
	return base
}

// countSilence counts a silent window, resets the receiver once TransmissionGap of them have passed, and records the window's power as silence.
func (d *Demodulator) countSilence(energy float32) {
	d.silenceCount++
	if d.silenceCount >= d.cfg.TransmissionGap {
		d.resetForNextTransmission()
	}
	d.recordSilenceStrength(energy)
}

// resetForNextTransmission drops the lock, the preamble progress and the AGC and PLL state, so that the next transmission is acquired from scratch.
func (d *Demodulator) resetForNextTransmission() {
	if d.pllLocked {
		d.lockLostIdx = d.totalSamplesProcessed
		d.unlockCount++
	}
	d.active = false
	d.preambleCount = 0
	d.preambleErrors = 0
	d.silenceCount = 0
	d.unlockPLL()
	d.pllLoop.SetLoopBandwidth(d.loopBandwidthAcq, d.loopDamping)
	d.pllLoop.Reset()
	d.usingTrackingBandwidth = false
	d.agc.Reset()
}

// markSignal records the power of a window with signal, as signal once the PLL is locked and as silence before, and starts the transmission if it
// was not active.
func (d *Demodulator) markSignal(energy float32) {
	if d.pllLocked {
		d.recordSignalStrength(energy)
	} else {
		d.recordSilenceStrength(energy)
	}
	if !d.active {
		d.active = true
		if d.transmissionStartIdx == 0 {
			d.transmissionStartIdx = d.totalSamplesProcessed
		}
	}
	d.silenceCount = 0
}

// normalizeAmplitude trains the AGC on the integrated magnitude and scales the sample to its level, before the PLL sees it, so that the PLL locks on a
// signal of steady amplitude. A zero sample is returned as it is.
func (d *Demodulator) normalizeAmplitude(i, q float32) (float32, float32) {
	mag := math32.Hypot(i, q)
	if mag > 0 {
		d.agc.Process(mag)
		return d.applyAGC(i, q)
	}
	return i, q
}

// forcedLockErrorStep scales the symbol step into the mean phase error under which the end of the preamble locks the PLL that never validated its own lock.
const forcedLockErrorStep = 0.8

// phaseStep returns the angle between neighbouring points of the constellation.
func (d *Demodulator) phaseStep() float32 {
	return twoPi / float32(d.cfg.constellationSize())
}

// payloadReady decides whether a window after the preamble is a payload symbol to decode: with a preamble, the PLL must be locked or the preamble's
// phase errors must allow locking it now. It also notes where the packet starts. Without a preamble every window is payload.
func (d *Demodulator) payloadReady() bool {
	if d.cfg.PreambleLength == 0 {
		return true
	}
	if d.packetStartIdx == 0 {
		d.packetStartIdx = d.totalSamplesProcessed + d.cfg.SamplesPerSymbol*2
	}
	return d.pllLocked || d.lockAfterPreamble()
}

// lockAfterPreamble locks the PLL at the end of a preamble that never validated the lock, if the mean phase error over it is small enough; with no
// phase error data, or too large an error, the PLL has not converged and the payload is not decoded.
func (d *Demodulator) lockAfterPreamble() bool {
	if d.phaseErrorCount <= 0 {
		return false
	}
	avgPhaseError := d.phaseErrorSum / float32(d.phaseErrorCount)
	if avgPhaseError < d.phaseStep()*forcedLockErrorStep {
		d.acquireLock()
		return true
	}
	return false
}

// lockPLL declares the PLL locked and narrows its bandwidth to tracking.
func (d *Demodulator) lockPLL() {
	d.pllLocked = true
	d.setTrackingBandwidth()
}

// acquireLock locks the PLL and, the first time since the last unlock, notes when and counts the lock.
func (d *Demodulator) acquireLock() {
	d.lockPLL()
	if d.lockAcquiredIdx == 0 {
		d.lockAcquiredIdx = d.totalSamplesProcessed
		d.lockCount++
	}
}

// Phase tracking: a phase error under the limit moves the PLL in full, a larger one (a noise spike, more likely than real drift) at a reduced gain.
const (
	// payloadLoopErrorStep scales the symbol step into the phase error limit of the loop update on a payload symbol.
	payloadLoopErrorStep = 0.7
	// largeErrorLoopGain scales a phase error over the limit before it reaches the loop.
	largeErrorLoopGain = 0.3
)

// decodePayload decides the symbol of a payload window from the AGC-normalized sample: it rotates the sample by the PLL phase, takes the nearest
// constellation point, records how far the sample is from it, and lets the error steer the PLL.
func (d *Demodulator) decodePayload(i, q float32) int {
	iRot, qRot := d.pllLoop.Rotate(i, q)
	phase := math32.Atan2(qRot, iRot)
	symbol := d.quantizePhase(phase)

	idealPhase := d.table.phases[symbol]
	errorI := iRot - math32.Cos(idealPhase)
	errorQ := qRot - math32.Sin(idealPhase)
	phaseError := wrapPi(phase - idealPhase)

	d.recordPhaseError(math32.Abs(phaseError))
	d.recordConstellationError(math32.Hypot(errorI, errorQ))
	d.updateLoop(phaseError, d.phaseStep()*payloadLoopErrorStep)
	return symbol
}

// recordPhaseError adds the magnitude of a phase error to the statistics reported by Quality. The sum and the count are the same ones that the preamble
// uses to validate the lock, so the payload continues them.
func (d *Demodulator) recordPhaseError(phaseErrorAbs float32) {
	d.phaseErrorSum += phaseErrorAbs
	d.phaseErrorSumSq += phaseErrorAbs * phaseErrorAbs
	d.phaseErrorCount++
	d.phaseErrorMin, d.phaseErrorMax = extend(d.phaseErrorCount == 1, phaseErrorAbs, d.phaseErrorMin, d.phaseErrorMax)
}

// recordConstellationError adds the distance of a sample from its constellation point to the statistics reported by Quality.
func (d *Demodulator) recordConstellationError(distance float32) {
	d.constellationErrorSum += distance
	d.constellationErrorSumSq += distance * distance
	d.constellationErrorCount++
	d.constellationErrorMin, d.constellationErrorMax = extend(d.constellationErrorCount == 1, distance, d.constellationErrorMin, d.constellationErrorMax)
}

// extend returns the range lo..hi widened to hold v, or the single value v if it is the first one.
func extend(first bool, v, lo, hi float32) (float32, float32) {
	if first {
		return v, v
	}
	if v < lo {
		lo = v
	}
	if v > hi {
		hi = v
	}
	return lo, hi
}

// updateLoop feeds a phase error to the PLL: in full if its magnitude is under limit, at largeErrorLoopGain of it otherwise.
func (d *Demodulator) updateLoop(phaseError, limit float32) {
	if math32.Abs(phaseError) < limit {
		d.pllLoop.Update(phaseError)
	} else {
		d.pllLoop.Update(phaseError * largeErrorLoopGain)
	}
}

// inPreamble reports whether the window is a preamble symbol: the preamble is not complete yet.
func (d *Demodulator) inPreamble() bool {
	return d.cfg.PreambleLength > 0 && d.preambleCount < d.cfg.PreambleLength
}

// trackPreamble follows the preamble: it compares the AGC-normalized sample with the symbol the preamble has at this position, steers the PLL with the
// phase error, counts the symbol as right or wrong, and locks the PLL once enough right ones have come with small enough errors.
func (d *Demodulator) trackPreamble(iAccum, qAccum float32) {
	// Use optimized preamble pattern for fast PLL lock (same as modulator)
	expected := d.preamblePattern(d.preambleCount)
	expectedPhase := d.table.phases[expected]

	phase := d.estimatePreamblePhase(iAccum, qAccum, expectedPhase)
	symbol := d.quantizePhase(phase)

	phaseError := wrapPi(phase - expectedPhase)

	symbolMatch := d.preambleSymbolMatches(symbol, expected, phaseError)

	d.recordPreambleError(phaseError)

	if symbolMatch {
		d.acceptPreambleSymbol(phaseError)
	} else {
		d.rejectPreambleSymbol()
	}
}

// Preamble phase estimate.
const (
	// preambleRawPhaseSymbols is the number of leading preamble symbols whose phase error is taken from the raw sample, to start the PLL quickly even in
	// noise; after them the error is taken from the PLL-corrected sample.
	preambleRawPhaseSymbols = 8
	// preambleLoopErrorStep scales the symbol step into the phase error limit of the loop update during the PLL-corrected part of the preamble.
	preambleLoopErrorStep = 0.6
)

// estimatePreamblePhase returns the phase of a preamble sample after the PLL correction, steering the PLL toward the phase the preamble expects.
func (d *Demodulator) estimatePreamblePhase(i, q, expectedPhase float32) float32 {
	if d.preambleCount < preambleRawPhaseSymbols {
		return d.acquirePreamblePhase(i, q, expectedPhase)
	}
	return d.refinePreamblePhase(i, q, expectedPhase)
}

// acquirePreamblePhase steers the PLL with the error of the raw sample, in full, and returns the phase after the correction. The error left after
// the correction goes into the lock validation window.
func (d *Demodulator) acquirePreamblePhase(i, q, expectedPhase float32) float32 {
	rawPhase := math32.Atan2(q, i)
	d.pllLoop.Update(wrapPi(rawPhase - expectedPhase))
	iRot, qRot := d.pllLoop.Rotate(i, q)
	phase := math32.Atan2(qRot, iRot)
	d.phaseErrorSum += math32.Abs(wrapPi(phase - expectedPhase))
	d.phaseErrorCount++
	return phase
}

// refinePreamblePhase steers the PLL with the error of the PLL-corrected sample, and returns the phase of the sample corrected by the updated PLL. The
// AGC is applied from the middle of the preamble or once locked, so that the gain does not jump at the start of the payload.
func (d *Demodulator) refinePreamblePhase(i, q, expectedPhase float32) float32 {
	iRot, qRot := d.pllLoop.Rotate(i, q)
	phase := d.rotatedPhase(iRot, qRot, d.pllLocked || d.preambleCount >= d.cfg.PreambleLength/2)
	d.updateLoop(wrapPi(phase-expectedPhase), d.phaseStep()*preambleLoopErrorStep)
	iRot, qRot = d.pllLoop.Rotate(i, q)
	return d.rotatedPhase(iRot, qRot, d.pllLocked)
}

// rotatedPhase returns the phase of a PLL-corrected sample, scaled by the AGC first if normalize is set; otherwise the AGC only learns its magnitude.
func (d *Demodulator) rotatedPhase(iRot, qRot float32, normalize bool) float32 {
	if normalize {
		iNorm, qNorm := d.applyAGC(iRot, qRot)
		return math32.Atan2(qNorm, iNorm)
	}
	if mag := math32.Hypot(iRot, qRot); mag > 0 {
		d.agc.Process(mag)
	}
	return math32.Atan2(qRot, iRot)
}

// Preamble symbol matching: a symbol that is not the expected one still counts if its phase error is small, or if it is a neighbour of the expected one
// with a little more error, because noise moves a sample to the next point. The limits are fractions of the symbol step.
const (
	// matchLeniency scales the symbol step into the phase error under which a wrong symbol still matches.
	matchLeniency = 1.0
	// tailMatchLeniency replaces it in the last tailMatchSymbols of the preamble, so that a noisy end does not restart the preamble.
	tailMatchLeniency = 1.5
	tailMatchSymbols  = 4
	// adjacentMatchLeniency scales the limit again when the symbol is next to the expected one.
	adjacentMatchLeniency = 1.2
)

// preambleSymbolMatches decides whether a quantized preamble symbol counts as the expected one, given the phase error of the sample from the expected
// phase.
func (d *Demodulator) preambleSymbolMatches(symbol, expected int, phaseError float32) bool {
	if symbol == expected {
		return true
	}
	leniency := float32(matchLeniency)
	if d.preambleCount >= d.cfg.PreambleLength-tailMatchSymbols {
		leniency = tailMatchLeniency
	}
	phaseDiff := math32.Abs(phaseError)
	limit := d.phaseStep() * leniency
	if phaseDiff < limit {
		return true
	}
	size := d.cfg.constellationSize()
	adjacent := symbol == (expected+1)%size || symbol == (expected-1+size)%size
	return adjacent && phaseDiff < limit*adjacentMatchLeniency
}

// The lock validation looks at the mean phase error of the latest preamble symbols. The window is not a ring: once it holds phaseWindowMax errors it is
// cut back to phaseWindowKeep, at the mean it had.
const (
	phaseWindowMax  = 20
	phaseWindowKeep = 12
)

// recordPreambleError adds the magnitude of a preamble symbol's phase error to the lock validation window, cutting the window back first if it is full.
func (d *Demodulator) recordPreambleError(phaseError float32) {
	if d.phaseErrorCount >= phaseWindowMax {
		avg := d.phaseErrorSum / float32(d.phaseErrorCount)
		d.phaseErrorSum = avg * float32(phaseWindowKeep)
		d.phaseErrorCount = phaseWindowKeep
	}
	d.phaseErrorSum += math32.Abs(phaseError)
	d.phaseErrorCount++
}

// Preamble lock validation. The PLL counts as locked after lockMinSymbols right preamble symbols, if the phase error is small: the mean error over the
// window of at least lockMinPhaseSamples errors under lockErrorStep of the symbol step, and the latest error under lockCurrentErrorFactor times that.
// With fewer errors in the window the last lenientLockTailSymbols of the preamble lock on the latest error alone, under lenientLockErrorStep.
const (
	lockMinSymbols         = 12
	lockMinPhaseSamples    = 8
	lockErrorStep          = 0.5
	lockCurrentErrorFactor = 2.0
	lenientLockTailSymbols = 2
	lenientLockErrorStep   = 0.7
)

// acceptPreambleSymbol counts a right preamble symbol, and locks the PLL if enough of them have come with small errors.
func (d *Demodulator) acceptPreambleSymbol(phaseError float32) {
	if d.preambleCount == 0 && d.preambleStartIdx == 0 {
		d.preambleStartIdx = d.totalSamplesProcessed
	}
	d.preambleCount++
	d.preambleErrors = 0
	if d.preambleCount >= lockMinSymbols {
		d.validateLock(phaseError)
	}
}

// validateLock locks the PLL if the phase errors of the preamble so far are small enough; phaseError is the latest one.
func (d *Demodulator) validateLock(phaseError float32) {
	if d.phaseErrorCount >= lockMinPhaseSamples {
		avgPhaseError := d.phaseErrorSum / float32(d.phaseErrorCount)
		limit := d.phaseStep() * lockErrorStep
		if avgPhaseError < limit && math32.Abs(phaseError) < limit*lockCurrentErrorFactor && !d.pllLocked {
			d.acquireLock()
		}
		return
	}
	if d.preambleCount >= d.cfg.PreambleLength-lenientLockTailSymbols {
		if math32.Abs(phaseError) < d.phaseStep()*lenientLockErrorStep && !d.pllLocked {
			d.lockPLL()
		}
	}
}

// Wrong preamble symbols are tolerated in a row, more of them as the preamble goes on and the PLL is more likely to have converged.
const (
	preambleMissesAtStart    = 4
	preambleMissesAfterStart = 6
	preambleMissesAfterHalf  = 8
	// preambleStartSymbols is the number of right symbols after which the tolerance rises from the first to the second.
	preambleStartSymbols = 4
)

// rejectPreambleSymbol counts a wrong preamble symbol, and restarts the preamble and unlocks the PLL once too many have come in a row.
func (d *Demodulator) rejectPreambleSymbol() {
	d.preambleErrors++
	if d.preambleErrors > d.preambleMissLimit() {
		d.preambleCount = 0
		d.preambleErrors = 0
		d.unlockPLL()
	}
}

// preambleMissLimit returns how many wrong symbols in a row the preamble tolerates at its present progress.
func (d *Demodulator) preambleMissLimit() int {
	switch {
	case d.preambleCount > d.cfg.PreambleLength/2:
		return preambleMissesAfterHalf
	case d.preambleCount > preambleStartSymbols:
		return preambleMissesAfterStart
	default:
		return preambleMissesAtStart
	}
}

func (d *Demodulator) integrateSymbol(samples []float32) (float32, float32) {
	env := d.table.envelope
	var iAcc, qAcc float32

	// Integrate interleaved IQ samples with matched filter (envelope)
	for i := range d.cfg.SamplesPerSymbol {
		base := i * 2
		envVal := env[i]
		iAcc += samples[base] * envVal
		qAcc += samples[base+1] * envVal
	}

	// Normalize by envelope energy to match QAM pattern
	if d.table.envelopeEnergy > 0 {
		inv := 1 / d.table.envelopeEnergy
		iAcc *= inv
		qAcc *= inv
	}

	return iAcc, qAcc
}

func (d *Demodulator) quantizePhase(phi float32) int {
	size := d.cfg.constellationSize()
	step := twoPi / float32(size)

	// Normalize phase to [0, 2π)
	phi = wrapTwoPi(phi)

	// Find nearest constellation point by computing distance to all points
	// This is more robust than simple rounding, especially near boundaries
	bestIdx := 0
	bestDist := float32(1e10)

	for i := range size {
		idealPhase := d.table.phases[i]
		// Compute angular distance (accounting for wrap-around)
		diff := wrapPi(phi - idealPhase)
		dist := math32.Abs(diff)
		if dist < bestDist {
			bestDist = dist
			bestIdx = i
		}
	}

	// Verify the best match is reasonable (within half a symbol step)
	// If not, there might be a phase ambiguity issue - check adjacent symbols
	idealPhase := d.table.phases[bestIdx]
	phaseDiff := wrapPi(phi - idealPhase)
	if math32.Abs(phaseDiff) > step*0.6 {
		// Phase is far from ideal - might be noise or phase ambiguity
		// Try adjacent symbols to see if they're closer
		nextIdx := (bestIdx + 1) % size
		prevIdx := (bestIdx - 1 + size) % size
		nextPhase := d.table.phases[nextIdx]
		prevPhase := d.table.phases[prevIdx]
		nextDiff := math32.Abs(wrapPi(phi - nextPhase))
		prevDiff := math32.Abs(wrapPi(phi - prevPhase))
		if nextDiff < math32.Abs(phaseDiff) {
			bestIdx = nextIdx
		} else if prevDiff < math32.Abs(phaseDiff) {
			bestIdx = prevIdx
		}
	}

	return bestIdx
}

func (d *Demodulator) applyAGC(i, q float32) (float32, float32) {
	mag := math32.Hypot(i, q)
	if mag <= 0 {
		return i, q
	}
	scaled := d.agc.Process(mag)
	gain := scaled / (mag + 1e-6)
	return i * gain, q * gain
}

func (d *Demodulator) estimateBytes(src buffer.Reader[float32]) int {
	if src == nil {
		return 0
	}
	length := src.Len()
	if length <= 0 {
		return 0
	}
	symbols := length / (d.cfg.SamplesPerSymbol * 2)
	return symbols * d.cfg.BitsPerSymbol / 8
}

// Reset clears internal state and prepares for new transmission.
func (d *Demodulator) Reset() {
	d.buffered = 0
	d.active = false
	d.preambleCount = 0
	d.preambleErrors = 0
	d.silenceCount = 0
	d.unlockPLL()
	if d.pllLoop != nil {
		// Ensure PLL is set to acquisition bandwidth for fast re-acquisition
		d.pllLoop.SetLoopBandwidth(d.loopBandwidthAcq, d.loopDamping)
		d.pllLoop.Reset()
		d.usingTrackingBandwidth = false
	}
	if d.agc != nil {
		d.agc.Reset()
	}
	d.signalStrengthSum = 0
	d.signalStrengthCount = 0
	d.silenceStrengthSum = 0
	d.silenceStrengthCount = 0
}

func symbolEnergy(samples []float32) float32 {
	var sum float32
	for _, v := range samples {
		sum += v * v
	}
	if len(samples) == 0 {
		return 0
	}
	return sum / float32(len(samples))
}

func (d *Demodulator) setTrackingBandwidth() {
	if d.pllLoop == nil || d.usingTrackingBandwidth {
		return
	}
	d.pllLoop.SetLoopBandwidth(d.loopBandwidthTrack, d.loopDamping)
	d.usingTrackingBandwidth = true
}

func (d *Demodulator) setAcquisitionBandwidth() {
	if d.pllLoop == nil || !d.usingTrackingBandwidth {
		return
	}
	d.pllLoop.SetLoopBandwidth(d.loopBandwidthAcq, d.cfg.LoopDamping)
	d.usingTrackingBandwidth = false
}

func (d *Demodulator) unlockPLL() {
	d.setAcquisitionBandwidth()
	d.pllLocked = false
	d.phaseErrorSum = 0
	d.phaseErrorCount = 0
	d.signalStrengthSum = 0
	d.signalStrengthCount = 0
	// Reset lock indices
	d.lockAcquiredIdx = 0
}

func (d *Demodulator) recordSignalStrength(power float32) {
	if power <= 0 {
		return
	}
	d.signalStrengthSum += power
	d.signalStrengthCount++
}

func (d *Demodulator) recordSilenceStrength(power float32) {
	if power <= 0 {
		return
	}
	d.silenceStrengthSum += power
	d.silenceStrengthCount++
}

func (d *Demodulator) averageSignalStrength() float32 {
	if d.signalStrengthCount == 0 {
		return 0
	}
	return d.signalStrengthSum / float32(d.signalStrengthCount)
}

func (d *Demodulator) averageSilenceStrength() float32 {
	if d.silenceStrengthCount == 0 {
		return 0
	}
	return d.silenceStrengthSum / float32(d.silenceStrengthCount)
}

// SNR returns the estimated SNR (in dB) of the last decoded symbols.
// Returns 0 if insufficient samples have been processed.
func (d *Demodulator) SNR() float32 {
	signalAvg := d.averageSignalStrength()
	silenceAvg := d.averageSilenceStrength()
	if signalAvg <= 0 || silenceAvg <= 0 {
		return 0
	}
	snrLinear := signalAvg / silenceAvg
	if snrLinear <= 0 {
		return 0
	}
	return 10 * math32.Log10(snrLinear)
}

// Quality implements modulation.Receiver.
func (d *Demodulator) Quality() modulation.QualityStats {
	stats := modulation.QualityStats{}

	// Calculate SNR from signal/silence strengths
	stats.SNR = d.SNR()

	// Average signal strength (in dB)
	signalAvg := d.averageSignalStrength()
	if signalAvg > 0 {
		stats.SignalStrength = 10.0 * math32.Log10(signalAvg)
	}

	// Phase error statistics
	if d.phaseErrorCount > 0 {
		avg := d.phaseErrorSum / float32(d.phaseErrorCount)
		var stdDev float32
		if d.phaseErrorCount > 1 {
			variance := (d.phaseErrorSumSq / float32(d.phaseErrorCount)) - (avg * avg)
			if variance > 0 {
				stdDev = math32.Sqrt(variance)
			}
		}
		stats.PhaseError = modulation.Stats{
			Average:     avg,
			Min:         d.phaseErrorMin,
			Max:         d.phaseErrorMax,
			StdDev:      stdDev,
			SampleCount: d.phaseErrorCount,
		}
	}

	// Frequency error: not implemented (would require frequency offset estimation)
	stats.FrequencyError = modulation.Stats{}

	// Constellation error statistics
	if d.constellationErrorCount > 0 {
		avg := d.constellationErrorSum / float32(d.constellationErrorCount)
		var stdDev float32
		if d.constellationErrorCount > 1 {
			variance := (d.constellationErrorSumSq / float32(d.constellationErrorCount)) - (avg * avg)
			if variance > 0 {
				stdDev = math32.Sqrt(variance)
			}
		}
		stats.ConstellationError = modulation.Stats{
			Average:     avg,
			Min:         d.constellationErrorMin,
			Max:         d.constellationErrorMax,
			StdDev:      stdDev,
			SampleCount: d.constellationErrorCount,
		}
	}

	return stats
}

// Transmission implements modulation.Receiver.
func (d *Demodulator) Transmission() modulation.TransmissionStats {
	isLocked := d.pllLocked && d.active
	return modulation.TransmissionStats{
		TransmissionStart: d.transmissionStartIdx,
		TransmissionEnd:   d.transmissionEndIdx,
		PacketStart:       d.packetStartIdx,
		PreambleStart:     d.preambleStartIdx,
		IsLocked:          isLocked,
		LockStart:         d.lockAcquiredIdx,
		LockEnd:           d.lockLostIdx,
		LockCount:         d.lockCount,
		UnlockCount:       d.unlockCount,
	}
}

// Params implements modulation.Receiver.
func (d *Demodulator) Params() modulation.TransmitterParams {
	power := d.cfg.Amplitude * d.cfg.Amplitude
	signalStrength := float32(0)
	if power > 0 {
		signalStrength = 10.0 * math32.Log10(power)
	}
	return modulation.TransmitterParams{
		BaudRate:         d.cfg.SymbolRate(),
		SampleRate:       d.cfg.SampleRate,
		SignalStrength:   signalStrength,
		Bandwidth:        d.cfg.RequiredBandwidth(),
		CarrierFrequency: d.cfg.CarrierHz,
	}
}

// preamblePattern returns the expected preamble symbol index for fast PLL lock.
// Must match the pattern used in modulator.go.
// Pattern design:
// - First M symbols: cover all M phases (0, 1, 2, 3 for QPSK) - resolves phase ambiguity
// - Next symbols: maximize phase transitions to help PLL track quickly
// - For QPSK: 0, 1, 2, 3, 0, 2, 1, 3, 0, 1, 2, 3, ...
func (d *Demodulator) preamblePattern(index int) int {
	M := d.cfg.constellationSize()

	// First M symbols: cover all phases (0, 1, 2, 3 for QPSK)
	if index < M {
		return index
	}

	// After covering all phases, use optimized pattern for fast PLL tracking
	// Pattern repeats every 2*M symbols: [0, 1, 2, 3, 0, 2, 1, 3] for QPSK
	patternIndex := (index - M) % (2 * M)
	if patternIndex < M {
		// First half: sequential 0, 1, 2, 3
		return patternIndex
	} else {
		// Second half: optimized transitions 0, 2, 1, 3
		offset := patternIndex - M
		switch offset {
		case 0:
			return 0
		case 1:
			return (M / 2) % M // 2 for QPSK
		case 2:
			return 1
		case 3:
			return (M/2 + 1) % M // 3 for QPSK
		default:
			// For M > 4, use a pattern that maximizes phase differences
			if offset%2 == 0 {
				return offset / 2
			} else {
				return (offset/2 + M/2) % M
			}
		}
	}
}
