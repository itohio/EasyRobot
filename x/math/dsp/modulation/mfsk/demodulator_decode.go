package mfsk

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/dsp"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// decodeSymbol decodes one symbol window, or returns -1 when the window yields no symbol: silence, a preamble window, or a window with no clear tone.
// The steps follow the signal: the energy gate (windowHasSignal), the tone of the window (detectTone), the carrier loop (trackCarrier), the preamble
// that the transmission begins with (trackPreamble) and the payload (recordPayloadSymbol).
func (d *Demodulator) decodeSymbol(samples []float32) int {
	if len(samples) == 0 {
		return -1
	}

	energy := symbolEnergy(samples)
	if !d.windowHasSignal(energy) {
		return -1
	}

	d.recordRawSignal(energy)
	toneIdx, phase, magnitude, secondBestMag := d.detectTone(samples)
	if toneIdx < 0 || magnitude < d.minMagnitude() {
		// Invalid detection (noise or ambiguous), or a tone too weak to trust
		return -1
	}

	d.trackCarrier(toneIdx, phase)

	if d.inPreamble() {
		d.trackPreamble(toneIdx)
		// Don't write preamble bytes
		return -1
	}

	d.recordPayloadSymbol(magnitude, secondBestMag)
	return toneIdx
}

// Energy gate: the window's mean power is compared with the power a signal at the target SNR would have.
const (
	// coarseEnergyScale scales the energy threshold into the level below which an idle receiver does not look at the window at all.
	coarseEnergyScale = 0.1
	// preambleEnergyScale scales it into the lower level used once a preamble has started, so that a weak signal that has been seen is not lost.
	preambleEnergyScale = 0.5
)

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
	if energy < base*coarseEnergyScale {
		// The quick check that spares an idle receiver the rest of the work on noise; such a window is not counted as silence.
		return false
	}
	if energy < d.idleThreshold(base) {
		d.countSilence()
		return false
	}
	d.startTransmission()
	return true
}

// idleThreshold returns the power a window needs to start a transmission, or to go on with a preamble that has started, given the energy threshold
// base. Without a usable threshold at the target SNR the configured EnergyThreshold is used.
func (d *Demodulator) idleThreshold(base float32) float32 {
	if d.preambleCount > 0 {
		return base * preambleEnergyScale
	}
	if base <= 0 {
		return d.cfg.EnergyThreshold
	}
	return base
}

// countSilence counts a silent window of an idle receiver, and resets the state once TransmissionGap of them have passed.
func (d *Demodulator) countSilence() {
	d.silenceCount++
	if d.silenceCount >= d.cfg.TransmissionGap {
		d.resetForNextTransmission()
	}
}

// resetForNextTransmission forgets the preamble and the loop state, counting the lock as lost if one was acquired, to look for the next transmission.
func (d *Demodulator) resetForNextTransmission() {
	if d.lockAcquiredIdx > 0 {
		d.lockLostIdx = d.totalSamplesProcessed
		d.unlockCount++
	}
	d.preambleCount = 0
	d.preambleErrors = 0
	d.silenceCount = 0
	if d.pllLoop != nil {
		d.pllLoop.Reset()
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

// The tone detection rejects a window whose two strongest tones are close, when there are more than minRatioCheckTones and up to maxRatioCheckTones tones.
const (
	// minToneRatio is the least ratio of the strongest tone's magnitude to the second strongest's.
	minToneRatio = 1.15
	// minRatioCheckTones is the number of tones above which the ratio is checked.
	minRatioCheckTones = 4
	// maxRatioCheckTones is the number of tones up to which the ratio is checked.
	maxRatioCheckTones = 16
)

// detectTone measures every tone of the constellation in the window with the Goertzel algorithm and returns the strongest, with its phase and
// magnitude and the second strongest's magnitude, or -1 if the window is ambiguous.
func (d *Demodulator) detectTone(samples []float32) (idx int, phase float32, magnitude float32, secondBestMag float32) {
	count := d.cfg.toneCount()
	bestMag := float32(0)
	secondBestMagVal := float32(0)
	bestIdx := 0
	bestPhase := float32(0)
	window := vec.Vector(samples)

	for i := range count {
		measurement := dsp.Goertzel(window, d.cfg.ToneFrequency(i), d.cfg.SampleRate)
		if measurement.Amplitude > bestMag {
			secondBestMagVal = bestMag
			bestMag = measurement.Amplitude
			bestPhase = measurement.Phase
			bestIdx = i
		} else if measurement.Amplitude > secondBestMagVal {
			secondBestMagVal = measurement.Amplitude
		}
	}

	// Require best tone to be significantly stronger than second best (helps reject noise). With more tones the check is too strict, because of the
	// frequency resolution limits, and with fewer it is not needed.
	if count > minRatioCheckTones && count <= maxRatioCheckTones && bestMag > 0 && secondBestMagVal > 0 {
		if bestMag/secondBestMagVal < minToneRatio {
			// Too close, likely noise - return invalid
			return -1, 0, 0, 0
		}
	}

	return bestIdx, bestPhase, bestMag, secondBestMagVal
}

// The weakest tone accepted, as a fraction of the configured EnergyThreshold. The more tones, the closer they are and the more noise they take.
const (
	// minMagnitudeScale is the fraction for up to 4 bits per symbol.
	minMagnitudeScale = 0.5
	// minMagnitudeScaleWide is the fraction for 5 to 7 bits per symbol.
	minMagnitudeScaleWide = 0.6
	// minMagnitudeScaleDense is the fraction for a dense constellation (denseBitsPerSymbol), where the tone spacing is the closest.
	minMagnitudeScaleDense = 0.3
)

// minMagnitude returns the weakest tone magnitude the receiver accepts: weaker ones are noise.
func (d *Demodulator) minMagnitude() float32 {
	scale := float32(minMagnitudeScale)
	if d.cfg.BitsPerSymbol >= denseBitsPerSymbol {
		scale = minMagnitudeScaleDense
	} else if d.cfg.BitsPerSymbol > 4 {
		scale = minMagnitudeScaleWide
	}
	return d.cfg.EnergyThreshold * scale
}

// inPreamble reports whether the receiver is still looking for the preamble: there is one, and not all of it has been seen.
func (d *Demodulator) inPreamble() bool {
	return d.cfg.PreambleLength > 0 && d.preambleCount < d.cfg.PreambleLength
}

// expectedPreambleTone returns the tone the next preamble symbol should have: the lowest and the highest alternating, the lowest first.
func (d *Demodulator) expectedPreambleTone() int {
	if d.preambleCount&1 == 1 {
		return d.cfg.toneCount() - 1
	}
	return 0
}

// trackCarrier updates the phase-locked loop with the phase error of the detected tone, to track a carrier frequency offset that moves all tones.
// During the preamble the phase of a tone is only a usable error when it is the expected one; during the payload the detected tone is taken as sent.
func (d *Demodulator) trackCarrier(toneIdx int, phase float32) {
	if d.inPreamble() && toneIdx != d.expectedPreambleTone() {
		return
	}
	d.pllLoop.Update(wrapPi(phase))
}

// The preamble's tolerance of noise. The tones of a dense constellation are close, and noise moves a detection to a neighbour.
const (
	// preambleToneTolerance is how far from the expected tone a preamble tone may be, in tones, from 8 bits per symbol on.
	preambleToneTolerance = 2
	// maxPreambleErrors is the number of mismatching preamble symbols in a row forgiven before the preamble starts over.
	maxPreambleErrors = 2
	// maxPreambleErrorsDense is the number forgiven from 8 bits per symbol on.
	maxPreambleErrorsDense = 6
	// denseBitsPerSymbol is the bits per symbol from which the constellation counts as dense.
	denseBitsPerSymbol = 8
)

// trackPreamble counts the detected tone as a preamble symbol if it matches the expected one, or as an error if it does not.
func (d *Demodulator) trackPreamble(toneIdx int) {
	if d.matchesPreamble(toneIdx) {
		d.countPreambleSymbol()
	} else {
		d.countPreambleError()
	}
}

// matchesPreamble reports whether the tone is the one the preamble should have now; with a dense constellation a tone next to it passes.
func (d *Demodulator) matchesPreamble(toneIdx int) bool {
	toneDiff := toneIdx - d.expectedPreambleTone()
	if toneDiff < 0 {
		toneDiff = -toneDiff
	}
	if d.cfg.BitsPerSymbol >= denseBitsPerSymbol {
		return toneDiff <= preambleToneTolerance
	}
	return toneDiff == 0
}

// countPreambleSymbol counts a matching preamble symbol; the last one acquires the lock.
func (d *Demodulator) countPreambleSymbol() {
	if d.preambleCount == 0 && d.preambleStartIdx == 0 {
		d.preambleStartIdx = d.totalSamplesProcessed
	}
	d.preambleCount++
	d.preambleErrors = 0
	if d.preambleCount >= d.cfg.PreambleLength {
		d.acquireLock()
	}
}

// acquireLock notes where the packet starts (after the preamble) and where the lock was acquired, the first time.
func (d *Demodulator) acquireLock() {
	if d.packetStartIdx == 0 {
		d.packetStartIdx = d.totalSamplesProcessed + d.cfg.SamplesPerSymbol
	}
	if d.lockAcquiredIdx == 0 {
		d.lockAcquiredIdx = d.totalSamplesProcessed
		d.lockCount++
	}
}

// countPreambleError counts a mismatching preamble symbol; too many in a row start the preamble over. Noise is forgiven a few.
func (d *Demodulator) countPreambleError() {
	maxErrors := maxPreambleErrors
	if d.cfg.BitsPerSymbol >= denseBitsPerSymbol {
		maxErrors = maxPreambleErrorsDense
	}
	d.preambleErrors++
	if d.preambleErrors > maxErrors {
		d.preambleCount = 0
		d.preambleErrors = 0
	}
}

// baselineNoiseFraction is the fraction of the signal power taken as noise power when the second strongest tone is not there at all.
const baselineNoiseFraction = 0.0001

// recordPayloadSymbol keeps what the SNR reported by Quality is made of, and where the transmission has been seen last. The signal power is the
// detected tone's magnitude squared; the noise power is the second strongest tone's, which is small for a clean signal and close to the best for a
// noisy one.
func (d *Demodulator) recordPayloadSymbol(magnitude, secondBestMag float32) {
	signalPower := magnitude * magnitude
	d.signalPowerSum += signalPower

	noisePower := secondBestMag * secondBestMag
	if noisePower <= 0 {
		noisePower = signalPower * baselineNoiseFraction
	}
	d.noisePowerSum += noisePower
	d.snrSampleCount++

	// The transmission is active here, and a decoded payload symbol is the last sign of it so far.
	d.transmissionEndIdx = d.totalSamplesProcessed
}
