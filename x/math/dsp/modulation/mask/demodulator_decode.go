package mask

import (
	"log"

	"github.com/chewxy/math32"
)

// decodeSymbol decodes one symbol window, or returns -1 when the window yields no symbol: silence, a preamble window, or a window after the lock was lost.
// The steps follow the signal: the energy gate (windowHasSignal), the amplitude of the window (detectAmplitude), the preamble that calibrates the AGC
// (trackPreamble), the payload (decodePayload), and the lock loss on a run of zero symbols (zeroRunLosesLock).
func (d *Demodulator) decodeSymbol(samples []float32) int {
	if len(samples) == 0 {
		return -1
	}

	energy := symbolEnergy(samples)
	if !d.windowHasSignal(energy) {
		return -1
	}

	d.recordRawSignal(energy)
	amplitude := d.detectAmplitude(samples)

	// The preamble is always required: its amplitudes calibrate the normalization of the payload.
	if d.preambleProgress < d.cfg.PreambleLength {
		d.trackPreamble(amplitude, energy)
		return -1
	}
	if !d.preambleDetected {
		return -1
	}

	symbol := d.decodePayload(amplitude, energy)

	if d.lockLost || d.zeroRunLosesLock(symbol) {
		return -1
	}
	return symbol
}

// Energy gate: the window's mean power is compared with the power a signal at the target SNR would have; with no usable SNR-based threshold (the
// configured fixed EnergyThreshold is all there is) the fixed threshold is used instead, scaled down.
const (
	// coarseEnergyScale scales the energy threshold into the level below which an idle receiver does not look at the window at all.
	coarseEnergyScale = 0.1
	// preambleEnergyScale scales it into the lower level used once a preamble has started, so that a weak signal that has been seen is not lost.
	preambleEnergyScale = 0.5
	// fixedEnergyScale scales the configured EnergyThreshold into the level used when it is the only threshold.
	fixedEnergyScale = 0.1
)

// energyThreshold returns the mean power a window needs to carry a signal at the target SNR, or the configured EnergyThreshold if there is no such
// threshold (an SNR of zero or less).
func (d *Demodulator) energyThreshold() float32 {
	base := d.cfg.EnergyThresholdForSNR(d.targetSNR)
	if base <= 0 {
		base = d.cfg.EnergyThreshold
	}
	return base
}

// windowHasSignal decides whether a symbol window carries signal. For silence it returns false, after counting it; for signal it returns true, after
// marking the transmission active. An active transmission is never cut by a quiet window, and once the preamble has been detected every window is
// taken for signal until the lock is lost.
func (d *Demodulator) windowHasSignal(energy float32) bool {
	if d.active {
		d.trackPower(energy, false)
		d.silenceCount = 0
		return true
	}
	base := d.energyThreshold()
	if d.belowCoarseThreshold(energy, base) {
		d.idleSeen = true
		return false
	}
	threshold := d.idleThreshold(base)
	d.trackPower(energy, energy >= threshold)
	if !(d.preambleDetected && !d.lockLost) && energy < threshold {
		d.idleSeen = true
		d.countSilence()
		return false
	}
	d.startTransmission()
	return true
}

// belowCoarseThreshold is the quick check that spares an idle receiver the rest of the work on noise: it reports whether the window is far below the
// energy threshold base, after adding its power to the background tracker. With the fixed threshold there is no coarse check.
func (d *Demodulator) belowCoarseThreshold(energy, base float32) bool {
	if base == d.cfg.EnergyThreshold {
		return false
	}
	if energy < base*coarseEnergyScale {
		d.powerTracker.UpdatePower(energy)
		return true
	}
	return false
}

// idleThreshold returns the power a window needs to start or continue a transmission that is not active yet, given the energy threshold base.
func (d *Demodulator) idleThreshold(base float32) float32 {
	if base == d.cfg.EnergyThreshold {
		return d.cfg.EnergyThreshold * fixedEnergyScale
	}
	if d.preambleProgress > 0 {
		return base * preambleEnergyScale
	}
	return base
}

// trackPower adds the window's power to the power tracker. When the window starts a transmission (signalStarts) the tracker still holds only the
// background, and its average is kept first for the SNR reported by Quality.
func (d *Demodulator) trackPower(energy float32, signalStarts bool) {
	if signalStarts && d.powerTracker.Count() > 0 {
		d.backgroundEMASnapshot = d.powerTracker.EMA()
	}
	d.powerTracker.UpdatePower(energy)
}

// countSilence counts a silent window of an idle receiver, and resets the lock state once TransmissionGap of them have passed.
func (d *Demodulator) countSilence() {
	d.silenceCount++
	if d.silenceCount >= d.cfg.TransmissionGap {
		d.resetLock()
	}
}

// startTransmission marks the transmission active at the window with signal, and notes where it starts.
func (d *Demodulator) startTransmission() {
	d.active = true
	if d.transmissionStartIdx == 0 {
		d.transmissionStartIdx = d.totalSamplesProcessed
	}
	d.silenceCount = 0
}

// recordRawSignal adds the magnitude of the window to the raw signal strength, the fallback of the signal strength reported by Quality.
func (d *Demodulator) recordRawSignal(energy float32) {
	d.rawSignalSum += math32.Sqrt(energy)
	d.rawSignalCount++
}

// detectAmplitude returns the amplitude the window carries: the coherent amplitude for a carrier (the signal is mixed down with the local carrier), the
// RMS envelope for baseband.
func (d *Demodulator) detectAmplitude(samples []float32) float32 {
	if d.cfg.CarrierHz > 0 {
		return d.coherentDetection(samples)
	}
	return envelopeDetection(samples)
}

// coherentDetection returns the amplitude of a window of a carrier signal: the window is mixed with the demodulator's own carrier, which runs on from
// window to window, and averaged.
func (d *Demodulator) coherentDetection(samples []float32) float32 {
	// Downconvert by mixing with carrier
	// Signal: A * envelope(t) * cos(2πfc*t + φ)
	// Mix with cos(2πfc*t): result = A * envelope(t) * (1 + cos(4πfc*t + 2φ)) / 2
	// After averaging (low-pass): A * envelope(t) / 2
	// So we need to multiply by 2 to get the actual amplitude
	var iAccum float32
	if len(d.readBuf) < len(samples) {
		d.readBuf = make([]float32, len(samples))
	}
	carrierBuf := d.readBuf[:len(samples)]
	d.carrier.Generate(carrierBuf)
	for i := range samples {
		iAccum += samples[i] * carrierBuf[i]
	}
	// Average - the scaling depends on envelope shape
	// For raised cosine with beta=0.35, average envelope ≈ 0.65
	// So we need to scale by approximately 2/0.65 ≈ 3.0
	// But let's use a more conservative factor and let AGC handle the rest
	amplitude := iAccum / float32(len(samples)) * 2.5
	if amplitude < 0 {
		amplitude = -amplitude
	}
	return amplitude
}

// trackPreamble takes the window as one symbol of the preamble: its amplitude is kept for the AGC calibration, and the last symbol of the preamble
// completes it.
func (d *Demodulator) trackPreamble(amplitude, energy float32) {
	if d.agcSamples != nil {
		d.agcSamples = append(d.agcSamples, amplitude)
	}
	if d.debugLogging {
		log.Printf("[PREAMBLE %d] amplitude=%.6f energy=%.6f expected_symbol=%d",
			d.preambleProgress, amplitude, energy, d.expectedPreambleSymbol(d.preambleProgress))
	}
	d.preambleProgress++
	if d.preambleProgress >= d.cfg.PreambleLength {
		d.completePreamble()
	}
}

// expectedPreambleSymbol returns the symbol the preamble has at index: the configured pattern, repeated, or the highest level and the lowest
// alternating.
func (d *Demodulator) expectedPreambleSymbol(index int) int {
	pattern := d.cfg.PreamblePattern
	if len(pattern) == 0 {
		if index%2 == 0 {
			return d.cfg.constellationSize() - 1
		}
		return 0
	}
	return pattern[index%len(pattern)]
}

// completePreamble marks the preamble detected, notes where the preamble, the packet and the lock begin, and calibrates the AGC from the preamble.
// The window after it is the first payload symbol.
func (d *Demodulator) completePreamble() {
	d.preambleDetected = true
	if d.preambleStartIdx == 0 {
		d.preambleStartIdx = d.totalSamplesProcessed - (d.cfg.PreambleLength * d.cfg.SamplesPerSymbol)
	}
	if d.packetStartIdx == 0 {
		d.packetStartIdx = d.totalSamplesProcessed + d.cfg.SamplesPerSymbol
	}
	if d.lockAcquiredIdx == 0 {
		d.lockAcquiredIdx = d.totalSamplesProcessed
		d.lockCount++
	}
	d.calibrateAGC()
}

// calibrateAGC derives the normalization of the payload from the amplitudes of the preamble, which alternates between the lowest and the highest level:
// the measured range is scaled to the expected one, and the average power of the preamble is the signal power reported by Quality.
func (d *Demodulator) calibrateAGC() {
	if len(d.agcSamples) == 0 {
		return
	}
	var avgPower float32
	d.agcMinLevel, d.agcMaxLevel, avgPower = preambleStats(d.agcSamples)
	d.signalEMASnapshot = avgPower

	expectedMinLevel := d.table.levels[0]
	expectedMaxLevel := d.table.levels[len(d.table.levels)-1]
	expectedRange := expectedMaxLevel - expectedMinLevel
	measuredRange := d.agcMaxLevel - d.agcMinLevel
	switch {
	case expectedRange > 0 && measuredRange > 0:
		d.agcGain = expectedRange / measuredRange
		d.agcReference = expectedMinLevel
	case d.agcMaxLevel > 0:
		// Fallback: use maximum level as reference
		d.agcReference = expectedMaxLevel / d.agcMaxLevel
		d.agcGain = 1.0 / d.agcReference
	default:
		d.agcReference = expectedMaxLevel
		d.agcGain = 1.0
	}

	if d.debugLogging {
		maxPower := d.agcMaxLevel * d.agcMaxLevel
		log.Printf("[AGC] preamble_detected min=%.6f max=%.6f gain=%.6f ref=%.6f signal_power=%.6f (avg) %.6f (max)",
			d.agcMinLevel, d.agcMaxLevel, d.agcGain, d.agcReference, avgPower, maxPower)
	}
}

// preambleStats returns the lowest and the highest amplitude of the preamble and the average power of its symbols.
func preambleStats(amplitudes []float32) (minAmp, maxAmp, avgPower float32) {
	minAmp, maxAmp = amplitudes[0], amplitudes[0]
	var sumPower float32
	for _, amp := range amplitudes {
		if amp < minAmp {
			minAmp = amp
		}
		if amp > maxAmp {
			maxAmp = amp
		}
		sumPower += amp * amp
	}
	return minAmp, maxAmp, sumPower / float32(len(amplitudes))
}

// debugSymbolLimit is the number of payload symbols the debug log describes.
const debugSymbolLimit = 50

// decodePayload returns the symbol the window carries, once the preamble has calibrated the AGC: the amplitude is normalized to the expected levels
// and quantized to the nearest one. The debug log describes the first debugSymbolLimit symbols.
func (d *Demodulator) decodePayload(amplitude, energy float32) int {
	normalized := d.applyAGC(amplitude)
	logged := d.debugLogging && d.symbolIndex < debugSymbolLimit
	if logged {
		d.logAmplitudeDebug(d.symbolIndex, amplitude, normalized, energy)
	}
	symbol := quantizeAmplitude(normalized, d.table.levels)
	if logged {
		d.logSymbolQuantization(d.symbolIndex, normalized, symbol, d.table.levels)
	}
	d.symbolIndex++
	return symbol
}

// applyAGC maps an amplitude to the scale of the expected levels, with the gain and reference the preamble set: (amplitude - measured minimum) * gain +
// expected minimum.
func (d *Demodulator) applyAGC(amplitude float32) float32 {
	return (amplitude-d.agcMinLevel)*d.agcGain + d.agcReference
}

// zeroRunLosesLock counts the zero symbols that follow one another, and reports whether LockLossThreshold of them have: the transmission has ended or the
// lock has slipped, and the lock state is reset to acquire the next transmission afresh. Any other symbol starts the count over.
func (d *Demodulator) zeroRunLosesLock(symbol int) bool {
	if symbol != 0 {
		d.zeroSymbolCount = 0
		return false
	}
	d.zeroSymbolCount++
	if d.zeroSymbolCount < d.cfg.LockLossThreshold {
		return false
	}
	d.lockLost = true
	if d.lockAcquiredIdx > 0 {
		d.lockLostIdx = d.totalSamplesProcessed
		d.unlockCount++
	}
	d.resetLock()
	return true
}
