package mpsk

import "github.com/chewxy/math32"

// The decoding of one symbol window, from the energy gate to the payload symbol. decodeSymbol is the sequence; every stage is a step of its own, in the
// order they run, with the constants of its decisions named next to it.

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

// forcedLockErrorStep scales the symbol step into the mean phase error under which the end of the preamble locks the PLL that never validated its own lock.
const forcedLockErrorStep = 0.8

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

// phaseStep returns the angle between neighbouring points of the constellation.
func (d *Demodulator) phaseStep() float32 {
	return twoPi / float32(d.cfg.constellationSize())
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
