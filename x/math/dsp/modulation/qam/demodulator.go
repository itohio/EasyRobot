package qam

import (
	"io"
	"log"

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

// Demodulator converts IQ samples back into QAM symbols using PLL + AGC.
type Demodulator struct {
	cfg   Config
	table constellationTable

	fifo     []float32
	buffered int
	readBuf  []float32

	pllLoop                *pll.Loop
	agc                    *agc.Filter
	loopBandwidthAcq       float32
	loopBandwidthTrack     float32
	loopDamping            float32
	usingTrackingBandwidth bool
	pllLocked              bool    // Track if PLL has converged
	targetSNR              float32 // Target SNR for threshold calculation

	silenceCount int
	active       bool // Track if we're in an active transmission

	// SNR tracking
	signalPowerSum float32 // Sum of signal power (ideal symbol magnitudes)
	noisePowerSum  float32 // Sum of noise power (error between received and ideal)
	snrSampleCount int     // Number of samples used for SNR calculation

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
	rawSignalSum          float32
	rawSignalCount        int

	// Error statistics
	phaseErrorSum           float32
	phaseErrorCount         int
	phaseErrorSumSq         float32
	phaseErrorMin           float32
	phaseErrorMax           float32
	constellationErrorSum   float32
	constellationErrorCount int
	constellationErrorMin   float32
	constellationErrorMax   float32
	constellationErrorSumSq float32

	tmpSymbol [1]byte

	// Debug state tracking
	symbolIndex   int  // Current symbol index for debugging
	debugLogging  bool // Enable debug logging
	lastLockState bool // Track lock state changes
}

// NewDemodulator builds a streaming demodulator with PLL and AGC enabled.
func NewDemodulator(cfg Config) (*Demodulator, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	symbolSamples := cfg.SamplesPerSymbol * 2
	// Use optimal PLL parameters based on target SNR (25dB) and preamble length
	targetSNR := float32(25.0) // Target 25dB SNR operation
	acqBw := cfg.OptimalAcquisitionBandwidth(targetSNR)
	trackBw := cfg.OptimalTrackingBandwidth(targetSNR)
	loopBw := cfg.LoopBandwidth
	if loopBw <= 0 {
		// Use optimal bandwidth - wider for acquisition if preamble exists
		if cfg.PreambleLength > 0 {
			loopBw = acqBw
		} else {
			loopBw = cfg.OptimalLoopBandwidth(targetSNR)
		}
	}
	damping := cfg.OptimalLoopDamping(targetSNR)
	pllLoop := pll.NewFromLoopBandwidth(loopBw, cfg.SymbolRate(), damping)

	agcFilter := agc.New(1.0, 0.001)
	agcFilter.SetSampleRate(cfg.SymbolRate())

	return &Demodulator{
		cfg:                    cfg,
		table:                  newConstellationTable(cfg),
		fifo:                   make([]float32, symbolSamples*2),
		pllLoop:                pllLoop,
		agc:                    agcFilter,
		loopBandwidthAcq:       acqBw,
		loopBandwidthTrack:     trackBw,
		loopDamping:            damping,
		usingTrackingBandwidth: false,
		targetSNR:              targetSNR,
		pllLocked:              cfg.PreambleLength == 0, // No preamble means start locked for noise-free
		lastLockState:          cfg.PreambleLength == 0,
		debugLogging:           false, // Enable via method if needed
	}, nil
}

// EnableDebugLogging enables debug logging for troubleshooting
func (d *Demodulator) EnableDebugLogging(enabled bool) {
	d.debugLogging = enabled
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

		sym := d.decodeSymbol(d.fifo[:symbolSamples])
		if sym >= 0 {
			d.tmpSymbol[0] = byte(sym)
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
	d.recordSNR(ideal, noiseMag)
	d.recordReceivedMagnitude(iRot, qRot)
	d.recordPhaseError(math32.Abs(phaseError))
	d.recordConstellationError(noiseMag)

	d.logDecoded(symbol, iRot, qRot, ideal, phaseError, noiseMag, mag, energy)
	d.updateLoop(phaseError, d.cfg.SymbolSeparationMetric()*loopErrorStep)

	d.symbolIndex++
	// The end of the transmission is the last window decoded while it was active.
	if d.active {
		d.transmissionEndIdx = d.totalSamplesProcessed
	}
	return symbol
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

func (d *Demodulator) quantizeSymbol(iVal, qVal float32) int {
	iGray, _ := d.table.quantizeAxis(iVal)
	qGray, _ := d.table.quantizeAxis(qVal)
	iBinary := grayToBinary(iGray, d.table.axisBits)
	qBinary := grayToBinary(qGray, d.table.axisBits)
	return (iBinary << d.table.axisBits) | qBinary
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
	return d.cfg.MaxBytesForSamples(length)
}

// Reset clears the internal buffering and control loops.
func (d *Demodulator) Reset() {
	d.buffered = 0
	d.active = false
	d.symbolIndex = 0
	d.unlockPLL()
	d.resetLoops()
}

func (d *Demodulator) resetLoops() {
	d.silenceCount = 0
	if d.pllLoop != nil {
		// Reset PLL to acquisition bandwidth for fast re-acquisition
		d.pllLoop.SetLoopBandwidth(d.loopBandwidthAcq, d.loopDamping)
		d.pllLoop.Reset()
		d.usingTrackingBandwidth = false
	}
	if d.agc != nil {
		d.agc.Reset()
	}
	// Reset SNR tracking
	d.signalPowerSum = 0
	d.noisePowerSum = 0
	d.snrSampleCount = 0
}

func (d *Demodulator) setTrackingBandwidth() {
	if d.pllLoop == nil || d.usingTrackingBandwidth {
		return
	}
	d.pllLoop.SetLoopBandwidth(d.loopBandwidthTrack, d.loopDamping)
	d.usingTrackingBandwidth = true
}

func (d *Demodulator) unlockPLL() {
	d.setAcquisitionBandwidth()
	d.pllLocked = false
	// Reset SNR tracking when unlocking
	d.signalPowerSum = 0
	d.noisePowerSum = 0
	d.snrSampleCount = 0
	// Reset lock indices
	d.lockAcquiredIdx = 0
}

// Quality implements modulation.Receiver.
func (d *Demodulator) Quality() modulation.QualityStats {
	stats := modulation.QualityStats{}

	// Calculate SNR
	if d.snrSampleCount > 0 && d.noisePowerSum > 0 {
		signalPower := d.signalPowerSum / float32(d.snrSampleCount)
		noisePower := d.noisePowerSum / float32(d.snrSampleCount)
		if noisePower > 0 {
			snrLinear := signalPower / noisePower
			if snrLinear > 0 {
				stats.SNR = 10.0 * math32.Log10(snrLinear)
			}
		}
	}

	// Calculate signal strength from received signal magnitude (after PLL correction)
	// This represents the actual received signal strength
	if d.rawSignalCount > 0 {
		avgMagnitude := d.rawSignalSum / float32(d.rawSignalCount)
		power := avgMagnitude * avgMagnitude
		if power > 0 {
			stats.SignalStrength = 10.0 * math32.Log10(power)
		}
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

// SNR returns the estimated SNR (in dB) of the last decoded symbols.
// Returns 0 if insufficient samples have been processed.
func (d *Demodulator) SNR() float32 {
	if d.snrSampleCount == 0 || d.noisePowerSum <= 0 {
		return 0
	}
	signalPower := d.signalPowerSum / float32(d.snrSampleCount)
	noisePower := d.noisePowerSum / float32(d.snrSampleCount)
	if noisePower <= 0 {
		return 0
	}
	snrLinear := signalPower / noisePower
	if snrLinear <= 0 {
		return 0
	}
	return 10 * math32.Log10(snrLinear)
}

func (d *Demodulator) setAcquisitionBandwidth() {
	if d.pllLoop == nil || !d.usingTrackingBandwidth {
		return
	}
	d.pllLoop.SetLoopBandwidth(d.loopBandwidthAcq, d.loopDamping)
	d.usingTrackingBandwidth = false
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
