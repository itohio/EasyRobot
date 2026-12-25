package qam

import (
	"log"

	"github.com/chewxy/math32"
)

// The decoding of one symbol window, from the energy gate to the payload symbol. decodeSymbol is the sequence; every stage is a step of its own, in the
// order they run, with the constants of its decisions named next to it. The steps have the names of the steps of the mpsk demodulator where they do the
// same thing; QAM has no preamble to track, so it has no preamble steps.

// decodeSymbol processes one symbol window of interleaved IQ samples and returns the symbol it carries, or -1 if it carries none (silence, or a quiet
// window of an idle receiver). The stages are steps of their own: the energy gate, the matched-filter integration, the amplitude normalization and the
// decision.
func (d *Demodulator) decodeSymbol(samples []float32) int {
	if len(samples) == 0 {
		return -1
	}

	energy := symbolEnergy(samples)
	if !d.windowHasSignal(energy) {
		return -1
	}

	iRaw, qRaw := d.integrateSymbol(samples)
	mag := math32.Hypot(iRaw, qRaw)
	i, q := d.normalizeAmplitude(iRaw, qRaw, mag)
	return d.decodePayload(i, q, energy, mag)
}

// coarseEnergyScale scales the energy threshold into the level below which an idle, unlocked receiver does not look at the window at all.
const coarseEnergyScale = 0.1

// energyThreshold returns the mean power a window needs to carry a signal at the target SNR.
func (d *Demodulator) energyThreshold() float32 {
	return d.cfg.EnergyThresholdForSNR(d.targetSNR)
}

// windowHasSignal decides whether a symbol window carries signal. For silence it returns false, after counting it; for signal it returns true, after
// marking the transmission active. An active transmission is never cut by a quiet window: the loops may still recover it.
func (d *Demodulator) windowHasSignal(energy float32) bool {
	if d.active {
		d.silenceCount = 0
		return true
	}
	base := d.energyThreshold()
	if !d.pllLocked && d.belowCoarseThreshold(energy, base) {
		return false
	}
	if energy < base {
		d.countSilence()
		return false
	}
	d.startTransmission(energy, base)
	return true
}

// belowCoarseThreshold is the quick check that spares an idle, unlocked receiver the rest of the work on noise: it reports whether the window is far
// below the energy threshold base.
func (d *Demodulator) belowCoarseThreshold(energy, base float32) bool {
	coarseThreshold := base * coarseEnergyScale
	if energy < coarseThreshold {
		if d.debugLogging {
			log.Printf("[SYMBOL %d] Coarse detection: skipped (energy=%.6f < threshold=%.6f, active=%v, locked=%v)",
				d.symbolIndex, energy, coarseThreshold, d.active, d.pllLocked)
		}
		return true
	}
	if d.debugLogging {
		log.Printf("[SYMBOL %d] Coarse detection: passed (energy=%.6f >= threshold=%.6f), continuing processing",
			d.symbolIndex, energy, coarseThreshold)
	}
	return false
}

// countSilence counts a silent window of an idle receiver, and resets the receiver once TransmissionGap of them have passed.
func (d *Demodulator) countSilence() {
	d.silenceCount++
	if d.silenceCount >= d.cfg.TransmissionGap {
		d.resetForNextTransmission()
	}
}

// resetForNextTransmission drops the lock and the AGC and PLL state, so that the next transmission is acquired from scratch.
func (d *Demodulator) resetForNextTransmission() {
	if d.pllLocked {
		d.lockLostIdx = d.totalSamplesProcessed
		d.unlockCount++
	}
	d.active = false
	d.unlockPLL()
	d.resetLoops()
}

// startTransmission marks the transmission active at the window with signal, and notes where it and its packet start. energy is the window's power and
// base the energy threshold, for the log.
func (d *Demodulator) startTransmission(energy, base float32) {
	d.active = true
	if d.transmissionStartIdx == 0 {
		d.transmissionStartIdx = d.totalSamplesProcessed
	}
	// Without a preamble the packet starts where the transmission does.
	if d.packetStartIdx == 0 {
		d.packetStartIdx = d.totalSamplesProcessed
	}
	if d.debugLogging {
		log.Printf("[SYMBOL %d] Signal detected: active=true (energy=%.6f >= threshold=%.6f)",
			d.symbolIndex, energy, base)
	}
	d.silenceCount = 0
}

func (d *Demodulator) integrateSymbol(samples []float32) (float32, float32) {
	var iAcc, qAcc float32
	env := d.table.envelope
	for i := range env {
		base := i * 2
		envVal := env[i]
		iAcc += samples[base] * envVal
		qAcc += samples[base+1] * envVal
	}
	if d.table.envelopeEnergy > 0 {
		inv := 1 / d.table.envelopeEnergy
		iAcc *= inv
		qAcc *= inv
	}
	return iAcc, qAcc
}

// The magnitudes of 16-QAM points (inner, middle, outer) at the scale the demodulator's AGC works at: an integrated magnitude within
// perfectMagnitudeTolerance of one of them is a clean symbol, whose amplitude the AGC must not touch.
var perfectMagnitudes = [...]float32{0.447214, 1.0, 1.341641}

const perfectMagnitudeTolerance = 0.1

// Debug logging of the AGC is limited to a few symbols: the region around symbol 51 (where a quantization error was chased) and symbol 19.
const (
	debugRegionFirst = 48
	debugRegionLast  = 54
	debugSymbol      = 19
)

// normalizeAmplitude trains the AGC on the integrated magnitude and, once the PLL is locked, scales the sample to its level before the PLL sees it, unless
// the magnitude is that of a clean constellation point: a clean signal is already at the right amplitude and the AGC would only mis-scale its small
// points. mag is the magnitude of (iRaw, qRaw).
func (d *Demodulator) normalizeAmplitude(iRaw, qRaw, mag float32) (float32, float32) {
	if mag > 0 {
		d.agc.Process(mag)
	}
	gainBefore := d.lockedAGCGain(mag)
	i, q := iRaw, qRaw
	applied := false
	if d.pllLocked && mag > 0 && !nearPerfectMagnitude(mag) {
		i, q = d.applyAGC(i, q)
		applied = true
	}
	if d.debugLogging && (d.inDebugRegion() || d.symbolIndex == debugSymbol) {
		log.Printf("[SYMBOL %d] INTEGRATION: iAcc=%.6f qAcc=%.6f, mag=%.6f", d.symbolIndex, iRaw, qRaw, mag)
		log.Printf("[SYMBOL %d] AGC: gain=%.6f, applied=%v, after: iAcc=%.6f qAcc=%.6f, mag=%.6f",
			d.symbolIndex, gainBefore, applied, i, q, math32.Hypot(i, q))
	}
	return i, q
}

// lockedAGCGain returns the gain the AGC applies to the magnitude mag once the PLL is locked, and 1 before. Reading it runs the AGC on mag once more,
// which moves it: the AGC is trained twice per locked window.
func (d *Demodulator) lockedAGCGain(mag float32) float32 {
	if mag > 0 && d.pllLocked {
		return d.agc.Process(mag) / mag
	}
	return 1
}

// nearPerfectMagnitude reports whether mag is within perfectMagnitudeTolerance of a constellation magnitude.
func nearPerfectMagnitude(mag float32) bool {
	for _, perfect := range perfectMagnitudes {
		if math32.Abs(mag-perfect) < perfectMagnitudeTolerance {
			return true
		}
	}
	return false
}

// inDebugRegion reports whether the symbol being decoded is in the debug region around symbol 51.
func (d *Demodulator) inDebugRegion() bool {
	return d.symbolIndex >= debugRegionFirst && d.symbolIndex <= debugRegionLast
}

// Phase tracking: a phase error under the limit moves the PLL in full, a larger one (a noise spike, more likely than real drift) at a reduced gain.
const (
	// loopErrorStep scales the separation of the constellation points into the phase error limit of the loop update.
	loopErrorStep = 0.7
	// largeErrorLoopGain scales a phase error over the limit before it reaches the loop.
	largeErrorLoopGain = 0.3
)

// decodePayload decides the symbol of a window with signal from the AGC-normalized sample (i, q), whose integrated magnitude was mag and whose window
// had the given energy: it rotates the sample by the PLL phase, picks the nearest constellation point, locks the PLL if it is not locked and the error
// allows, records how far the sample is from the point, and lets the phase error steer the PLL.
func (d *Demodulator) decodePayload(i, q, energy, mag float32) int {
	iRot, qRot := d.pllLoop.Rotate(i, q)
	phase := math32.Atan2(qRot, iRot)
	symbol := d.quantizeSymbol(iRot, qRot)
	ideal := d.table.points[symbol]
	phaseError := wrapPi(phase - math32.Atan2(ideal.q, ideal.i))

	if !d.pllLocked {
		d.lockIfConverged(phaseError, energy, symbol)
	}
	d.logLockChange()

	noiseMag := math32.Hypot(iRot-ideal.i, qRot-ideal.q)
	// The statistics are of the signal: an active transmission still decodes the quiet windows after its packet (the loops may recover it), but a
	// window with no signal is a sample at the origin whose distance from its "ideal" point is the point's own magnitude, not noise.
	if energy >= d.energyThreshold() {
		d.recordSNR(ideal, noiseMag)
		d.recordReceivedMagnitude(iRot, qRot)
		d.recordPhaseError(math32.Abs(phaseError))
		d.recordConstellationError(noiseMag)
	}

	d.logDecoded(symbol, iRot, qRot, ideal, phaseError, noiseMag, mag, energy)
	d.updateLoop(phaseError, d.cfg.SymbolSeparationMetric()*loopErrorStep)

	d.symbolIndex++
	// The end of the transmission is the last window decoded while it was active.
	if d.active {
		d.transmissionEndIdx = d.totalSamplesProcessed
	}
	return symbol
}

// The PLL counts as locked when a decided symbol's phase error is under lockErrorStep of the separation between constellation points and the window has
// at least lockEnergyScale times the energy threshold, so that a lock is not taken on noise.
const (
	lockErrorStep   = 0.5
	lockEnergyScale = 1.5
)

// lockIfConverged locks the PLL if the phase error of the symbol just decided (phaseError, for symbol) and the window's energy are in range.
func (d *Demodulator) lockIfConverged(phaseError, energy float32, symbol int) {
	maxAllowedError := d.cfg.SymbolSeparationMetric() * lockErrorStep
	phaseErrorAbs := math32.Abs(phaseError)
	if phaseErrorAbs < maxAllowedError && energy >= d.energyThreshold()*lockEnergyScale {
		d.acquireLock()
		if d.debugLogging {
			log.Printf("[SYMBOL %d] PLL LOCK ACHIEVED: phaseError=%.6f (max=%.6f), energy=%.6f, symbol=%d (0x%x)",
				d.symbolIndex, phaseError, maxAllowedError, energy, symbol, symbol)
		}
	} else if d.debugLogging {
		log.Printf("[SYMBOL %d] PLL not locked: phaseError=%.6f (max=%.6f), energy=%.6f",
			d.symbolIndex, phaseErrorAbs, maxAllowedError, energy)
	}
}

// acquireLock locks the PLL, narrows its bandwidth to tracking and, the first time since the last unlock, notes when and counts the lock. Without a
// preamble the packet starts where the lock is acquired, if the transmission has not marked it already.
func (d *Demodulator) acquireLock() {
	d.pllLocked = true
	d.setTrackingBandwidth()
	d.lastLockState = true
	if d.lockAcquiredIdx == 0 {
		d.lockAcquiredIdx = d.totalSamplesProcessed
		d.lockCount++
		if d.packetStartIdx == 0 {
			d.packetStartIdx = d.totalSamplesProcessed
		}
	}
}

// logLockChange logs, if debug logging is on, that the lock was lost since the last window, and remembers the lock state.
func (d *Demodulator) logLockChange() {
	if d.debugLogging && d.pllLocked != d.lastLockState {
		if !d.pllLocked {
			log.Printf("[SYMBOL %d] PLL UNLOCKED (lock lost)", d.symbolIndex)
		}
		d.lastLockState = d.pllLocked
	}
}

// minNoisePower is the floor of the noise power of one symbol: a clean signal's error is rounding noise, and without a floor the SNR would be infinite.
const minNoisePower = 1e-10

// recordSNR adds one decided symbol to the SNR estimate: the power of the ideal point is the signal, the power of the distance of the sample from it
// (noiseMag) is the noise.
func (d *Demodulator) recordSNR(ideal iqPoint, noiseMag float32) {
	idealMag := math32.Hypot(ideal.i, ideal.q)
	signalPower := idealMag * idealMag
	d.signalPowerSum += signalPower

	noisePower := noiseMag * noiseMag
	if noisePower < minNoisePower {
		noisePower = minNoisePower
	}
	d.noisePowerSum += noisePower
	d.snrSampleCount++
}

// recordReceivedMagnitude adds the magnitude of the sample after the PLL correction to the signal strength reported by Quality.
func (d *Demodulator) recordReceivedMagnitude(iRot, qRot float32) {
	receivedMag := math32.Hypot(iRot, qRot)
	d.rawSignalSum += receivedMag
	d.rawSignalCount++
}

// recordPhaseError adds the magnitude of a phase error to the statistics reported by Quality.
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
		if d.debugLogging {
			log.Printf("[SYMBOL %d] Large phase error: using reduced PLL update (%.6f * %.1f)",
				d.symbolIndex, phaseError, float32(largeErrorLoopGain))
		}
	}
}

// logDecoded logs the decision and its errors if debug logging is on. noiseMag is the distance of the sample from the point, mag the integrated
// magnitude before the AGC. Reading the AGC gain for the log runs the AGC on mag, which moves it: debug logging has always changed the decoding.
func (d *Demodulator) logDecoded(symbol int, iRot, qRot float32, ideal iqPoint, phaseError, noiseMag, mag, energy float32) {
	if !d.debugLogging {
		return
	}
	agcGain := d.lockedAGCGain(mag)
	log.Printf("[SYMBOL %d] Decoded: symbol=%d (0x%x), I=%.6f Q=%.6f, ideal I=%.6f Q=%.6f",
		d.symbolIndex, symbol, symbol, iRot, qRot, ideal.i, ideal.q)
	log.Printf("[SYMBOL %d] Errors: phase=%.6f rad, rotation=%.6f, AGC_gain=%.6f, locked=%v",
		d.symbolIndex, phaseError, noiseMag, agcGain, d.pllLocked)
	if d.inDebugRegion() {
		log.Printf("[SYMBOL %d] *** POSITION 51 REGION ***: iRot=%.6f qRot=%.6f, energy=%.6f",
			d.symbolIndex, iRot, qRot, energy)
	}
}
