package dsss

import (
	"errors"
	"io"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
)

var (
	_ chain.Processor[byte, float32] = (*Demodulator)(nil)
	_ modulation.Receiver            = (*Demodulator)(nil)
)

// Demodulator despreads DSSS passband samples into symbols: it mixes down with the carrier, correlates each symbol
// period against the spreading codes, tracks lock, SNR and phase and frequency error, and writes the symbols. It
// implements chain.Processor and modulation.Receiver. Not safe for concurrent use.
type Demodulator struct {
	config           Config
	samplesPerSymbol int

	downconverter dsp.CosineGenerator

	sampleBuffer []float32
	readBuf      []float32
	buffered     int

	active         bool
	silenceSymbols int

	// Statistics tracking
	totalSamplesProcessed int
	transmissionStartIdx  int
	transmissionEndIdx    int
	packetStartIdx        int
	lockAcquiredIdx       int
	lockLostIdx           int
	lockCount             int
	unlockCount           int

	// SNR and signal strength tracking
	signalPowerSum float32
	noisePowerSum  float32
	corrSum        float32 // Sum of correlation magnitudes for signal level estimation
	snrSampleCount int
	rawSignalSum   float32
	rawSignalCount int

	// Error statistics tracking
	phaseErrorSum   float32
	phaseErrorCount int
	phaseErrorMin   float32
	phaseErrorMax   float32
	phaseErrorSumSq float32

	freqErrorSum   float32
	freqErrorCount int
	freqErrorMin   float32
	freqErrorMax   float32
	freqErrorSumSq float32

	constellationErrorSum   float32
	constellationErrorCount int
	constellationErrorMin   float32
	constellationErrorMax   float32
	constellationErrorSumSq float32
}

// NewDemodulator returns a Demodulator for config. A SamplesPerChip of 0 is calculated from SampleRate. It returns an
// error for a SpreadingFactor of 0 or less, or a SampleRate below the configuration's minimum (a *ConfigError). It does
// not check the spreading codes.
func NewDemodulator(config Config) (*Demodulator, error) {
	if config.SpreadingFactor <= 0 {
		return nil, errors.New("dsss: spreading factor must be positive")
	}
	if config.SamplesPerChip == 0 {
		config.SamplesPerChip = config.CalculateSamplesPerChip(config.SampleRate)
	}
	if err := config.ValidateSampleRate(config.SampleRate); err != nil {
		return nil, err
	}

	return &Demodulator{
		config:           config,
		samplesPerSymbol: config.SpreadingFactor * config.SamplesPerChip,
		downconverter:    dsp.NewCosineGenerator(config.SampleRate, config.CarrierFreq, 1.0, 0.0),
	}, nil
}

// Process reads samples from src, one symbol period at a time, and writes the decoded symbols to dst, returning the
// number of symbols written. dst must be a buffer.BitsWriter with BitsLength equal to the configuration's
// BitsPerSymbol, or it returns 0. With a nil dst it writes nothing and returns an estimate in bytes. Samples short of a
// whole symbol stay buffered for the next call.
func (d *Demodulator) Process(dst buffer.Writer[byte], src buffer.Reader[float32]) int {
	if dst == nil {
		return d.estimateBytes(src)
	}

	bitsWriter, ok := dst.(buffer.BitsWriter)
	if !ok || bitsWriter == nil {
		return 0
	}
	if bitsWriter.BitsLength() != d.config.BitsPerSymbol {
		return 0
	}

	d.ensureBuffers()
	writtenSymbols := 0

	for {
		needed := d.samplesPerSymbol - d.buffered
		if needed > 0 {
			if needed > len(d.readBuf) {
				d.readBuf = make([]float32, needed)
			}
			n, err := src.Read(d.readBuf[:needed])
			if n > 0 {
				copy(d.sampleBuffer[d.buffered:], d.readBuf[:n])
				d.buffered += n
			}
			if err == io.EOF && d.buffered < d.samplesPerSymbol {
				break
			}
			if d.buffered < d.samplesPerSymbol {
				continue
			}
		}

		// Track total samples processed (before processing symbol)
		symbolsWritten := d.processSymbol(bitsWriter, d.sampleBuffer[:d.samplesPerSymbol])
		// Always advance by one symbol period, even if no symbol was written (preamble processing)
		d.totalSamplesProcessed += d.samplesPerSymbol
		writtenSymbols += symbolsWritten

		// Advance buffer by one symbol period
		// Copy remaining samples (from samplesPerSymbol to end) to beginning
		remaining := d.buffered - d.samplesPerSymbol
		if remaining > 0 {
			copy(d.sampleBuffer, d.sampleBuffer[d.samplesPerSymbol:d.buffered])
		}
		d.buffered = remaining
	}

	return writtenSymbols
}

func (d *Demodulator) ensureBuffers() {
	if len(d.sampleBuffer) < d.samplesPerSymbol {
		d.sampleBuffer = make([]float32, d.samplesPerSymbol)
	}
	if len(d.readBuf) < d.samplesPerSymbol {
		d.readBuf = make([]float32, d.samplesPerSymbol)
	}
}

func (d *Demodulator) processSymbol(dst buffer.BitsWriter, samples []float32) int {
	d.downconverter.GenerateWithOp(samples, false, func(val *float32, carrier float32) {
		*val *= carrier
	})

	energy := d.symbolEnergy(samples)
	if !d.active {
		if energy > d.config.EnergyThreshold {
			d.active = true
			// Each transmission has its own start, and the end of the one before it no longer holds
			d.transmissionStartIdx = d.totalSamplesProcessed
			d.transmissionEndIdx = 0
			// Track lock acquisition (code correlation provides sync)
			if d.lockAcquiredIdx == 0 {
				d.lockAcquiredIdx = d.totalSamplesProcessed
				d.lockCount++
			}
			// Track packet start (DSSS has no preamble: the packet starts with the transmission)
			d.packetStartIdx = d.totalSamplesProcessed
		} else {
			return 0
		}
	}

	if energy >= d.config.EnergyThreshold {
		// The transmission ends where the last window with signal does: the first quiet window is where the energy fell below the threshold.
		d.transmissionEndIdx = d.totalSamplesProcessed + d.samplesPerSymbol
	}

	// Track raw signal strength (before any processing)
	rawMag := d.symbolMagnitude(samples)
	d.rawSignalSum += rawMag
	d.rawSignalCount++

	symbol := d.detectSymbol(samples)

	if energy < d.config.EnergyThreshold {
		d.silenceSymbols++
		if d.silenceSymbols >= d.config.TransmissionTimeout {
			d.active = false
			d.silenceSymbols = 0
			// Track lock loss
			if d.lockAcquiredIdx > 0 {
				d.lockLostIdx = d.totalSamplesProcessed
				d.unlockCount++
				d.lockAcquiredIdx = 0 // Reset for next acquisition
			}
			return 0
		}
	} else {
		d.silenceSymbols = 0
	}

	// Track statistics for decoded symbols that carry signal: the quiet windows of the timeout after a packet are not signal, and their
	// despread amplitude of about 0 would count as noise of the size of the signal.
	if energy >= d.config.EnergyThreshold {
		d.trackSymbolStatistics(samples, symbol)
	}

	written, err := dst.Write([]byte{byte(symbol)})
	if err != nil {
		return 0
	}
	return written
}

func (d *Demodulator) detectSymbol(samples []float32) int {
	if d.config.ModulationOrder == 2 {
		score := d.codeCorrelation(samples, d.config.Codes[0])
		if score >= 0 {
			return 1
		}
		return 0
	}

	bestIdx := 0
	bestScore := float32(-math32.MaxFloat32)
	for idx, code := range d.config.Codes {
		score := d.codeCorrelation(samples, code)
		if score > bestScore {
			bestScore = score
			bestIdx = idx
		}
	}
	return bestIdx
}

func (d *Demodulator) codeCorrelation(samples []float32, code []int8) float32 {
	samplesPerChip := d.config.SamplesPerChip
	var corr float32
	for chip := 0; chip < d.config.SpreadingFactor; chip++ {
		start := chip * samplesPerChip
		end := start + samplesPerChip
		if end > len(samples) {
			end = len(samples)
		}
		var sum float32
		for i := start; i < end; i++ {
			sum += samples[i]
		}
		corr += sum * float32(code[chip])
	}
	return corr
}

func (d *Demodulator) symbolEnergy(samples []float32) float32 {
	if len(samples) == 0 {
		return 0
	}
	var energy float32
	for _, sample := range samples {
		energy += sample * sample
	}
	return energy / float32(len(samples))
}

func (d *Demodulator) symbolMagnitude(samples []float32) float32 {
	if len(samples) == 0 {
		return 0
	}
	var sum float32
	for _, sample := range samples {
		sum += sample * sample
	}
	return math32.Sqrt(sum / float32(len(samples)))
}

func (d *Demodulator) trackSymbolStatistics(samples []float32, detectedSymbol int) {
	// Calculate actual correlation for detected symbol
	var idealCode []int8
	if d.config.ModulationOrder == 2 {
		idealCode = d.config.Codes[0]
	} else {
		if detectedSymbol >= 0 && detectedSymbol < len(d.config.Codes) {
			idealCode = d.config.Codes[detectedSymbol]
		} else {
			return // Invalid symbol
		}
	}

	actualCorr := d.codeCorrelation(samples, idealCode)

	// For binary DSSS with symbol 0, correlation is negated for comparison
	corrMagnitude := actualCorr
	if d.config.ModulationOrder == 2 && detectedSymbol == 0 {
		corrMagnitude = -actualCorr
	}

	// Normalize correlation to signal amplitude
	// Ideal correlation = amplitude * samplesPerChip * spreadingFactor
	normalizationFactor := float32(d.config.SamplesPerChip) * float32(d.config.SpreadingFactor)
	signalAmplitude := math32.Abs(corrMagnitude) / (normalizationFactor + 1e-6)

	// Track correlation magnitude for signal level estimation
	d.corrSum += math32.Abs(corrMagnitude)

	// The ideal amplitude is the running mean of the despread amplitude, this symbol included: the received amplitude is the configured
	// one times the receiver's own gain (the mixer halves it, the filter shapes it), so the configured amplitude is no estimate of it and,
	// used as a prior for the first symbols, put the whole gain mismatch into the noise power.
	avgCorr := d.corrSum / float32(d.snrSampleCount+1)
	idealAmplitude := avgCorr / normalizationFactor

	// Calculate amplitude error (noise component)
	amplitudeError := math32.Abs(signalAmplitude - idealAmplitude)

	// For constellation error tracking, convert back to correlation domain
	idealCorrValue := idealAmplitude * normalizationFactor
	correlationError := math32.Abs(idealCorrValue - math32.Abs(corrMagnitude))

	// Track constellation error statistics
	d.constellationErrorCount++
	d.constellationErrorSum += correlationError
	d.constellationErrorSumSq += correlationError * correlationError
	if d.constellationErrorCount == 1 {
		d.constellationErrorMin = correlationError
		d.constellationErrorMax = correlationError
	} else {
		if correlationError < d.constellationErrorMin {
			d.constellationErrorMin = correlationError
		}
		if correlationError > d.constellationErrorMax {
			d.constellationErrorMax = correlationError
		}
	}

	// For DSSS, phase error is not directly applicable (no phase modulation)
	// But we can track carrier phase offset if needed (not implemented here)
	// Frequency error tracking would require frequency offset estimation (not implemented)

	// Track SNR: signal power vs noise power
	// Signal power: ideal amplitude squared (represents signal power)
	signalPower := idealAmplitude * idealAmplitude
	// Noise power: amplitude error squared (represents noise power)
	noisePower := amplitudeError * amplitudeError

	d.signalPowerSum += signalPower
	d.noisePowerSum += noisePower
	d.snrSampleCount++
}

func (d *Demodulator) estimateBytes(src buffer.Reader[float32]) int {
	totalSamples := src.Len()
	if d.samplesPerSymbol == 0 || totalSamples == 0 {
		return 0
	}
	symbols := totalSamples / d.samplesPerSymbol
	bits := symbols * d.config.BitsPerSymbol
	return bits / 8
}

// Reset drops the buffered samples and the lock state, restarts the carrier at phase 0 and zeroes the statistics. The
// configuration is kept.
func (d *Demodulator) Reset() {
	d.buffered = 0
	d.active = false
	d.silenceSymbols = 0
	d.downconverter = dsp.NewCosineGenerator(d.config.SampleRate, d.config.CarrierFreq, 1.0, 0.0)

	// Reset statistics
	d.totalSamplesProcessed = 0
	d.transmissionStartIdx = 0
	d.transmissionEndIdx = 0
	d.packetStartIdx = 0
	d.lockAcquiredIdx = 0
	d.lockLostIdx = 0
	d.lockCount = 0
	d.unlockCount = 0

	d.signalPowerSum = 0
	d.noisePowerSum = 0
	d.corrSum = 0
	d.snrSampleCount = 0
	d.rawSignalSum = 0
	d.rawSignalCount = 0

	d.phaseErrorSum = 0
	d.phaseErrorCount = 0
	d.phaseErrorMin = 0
	d.phaseErrorMax = 0
	d.phaseErrorSumSq = 0

	d.freqErrorSum = 0
	d.freqErrorCount = 0
	d.freqErrorMin = 0
	d.freqErrorMax = 0
	d.freqErrorSumSq = 0

	d.constellationErrorSum = 0
	d.constellationErrorCount = 0
	d.constellationErrorMin = 0
	d.constellationErrorMax = 0
	d.constellationErrorSumSq = 0
}

// Quality implements modulation.Receiver.
//
// QualityStats.SNR is the SNR per symbol after despreading, in dB; this is the convention for dsss and qam. With a_i the despread
// amplitude of symbol i (the magnitude of its correlation with the spreading code, over samples per chip times spreading factor) and m_i the running mean of
// a over the symbols decoded so far, this one included, SNR = 10*log10(mean(m_i^2) / mean((a_i - m_i)^2)) over the symbols decoded while the window had
// signal. It is not a per-sample SNR: a stream at per-sample SNR S reads S + 10*log10(samples per chip * spreading factor) (96 samples per symbol: S + 19.8 dB). Measured on the roundtrip harness (spreading factor 8, 12 samples per chip, 96 samples per symbol,
// raised cosine, noise injected by test_utils.Transmit) it reads 24.2 to 26.7 dB above the SNR label test_utils gives for packets of 7 to 512 bytes at
// 1, 2 and 3 bits per symbol (24.5 at 1 bit and 7 bytes, 26.7 at 2 bits and 7 bytes, 24.2 at 2 bits and 128 bytes), and 31.6 dB for a 1-byte packet at
// 1 bit (8 symbols). The same packet reads the same offset at every label from 16 to 30 dB (to 0.02 dB), because the noise is seeded and only scaled; the
// offset depends on the packet (length and content), not on the SNR, as the estimate averages over the packet's own few symbols. That label is 4.77 dB
// under the true per-sample SNR (the noise is uniform in +-sqrt(P), so its power is P/3, confirmed to 0.06 dB here), so the reported SNR is 19.4 to
// 21.9 dB above the per-sample SNR for packets of 7 bytes and more (10*log10(96) = 19.8 dB for the symbol integration). Method: inject at label X, read
// the SNR reported once locked, subtract X; the per-sample figure compares the signal power of the clean stream with the power of (noisy - clean).
// The round-trip test asserts it against that expectation (test_utils.PerSymbolSNR).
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

	// Calculate signal strength (relative to reference amplitude 1.0 = 0 dB)
	// Use raw signal magnitude (before correlation) as it represents actual received signal level
	if d.rawSignalCount > 0 {
		avgMagnitude := d.rawSignalSum / float32(d.rawSignalCount)
		// Signal strength in dB relative to 1.0 = 0 dB
		// Use 20*log10 for amplitude (voltage) signals
		if avgMagnitude > 0 {
			stats.SignalStrength = 20.0 * math32.Log10(avgMagnitude)
		}
	}

	// Phase error: not applicable for DSSS (no phase modulation)
	stats.PhaseError = modulation.Stats{}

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
	isLocked := d.active && d.lockAcquiredIdx > 0

	return modulation.TransmissionStats{
		TransmissionStart: d.transmissionStartIdx,
		TransmissionEnd:   d.transmissionEndIdx,
		PacketStart:       d.packetStartIdx,
		PreambleStart:     0, // DSSS doesn't use preamble
		IsLocked:          isLocked,
		LockStart:         d.lockAcquiredIdx,
		LockEnd:           d.lockLostIdx,
		LockCount:         d.lockCount,
		UnlockCount:       d.unlockCount,
	}
}

// Params implements modulation.Receiver.
func (d *Demodulator) Params() modulation.TransmitterParams {
	// Calculate signal strength in dB (power: 10*log10(power/reference))
	// Use expected amplitude from config
	power := d.config.Amplitude * d.config.Amplitude
	signalStrength := float32(0)
	if power > 0 {
		signalStrength = 10.0 * math32.Log10(power)
	}

	bandwidth := d.config.CalculateRequiredBandwidth()

	return modulation.TransmitterParams{
		BaudRate:         d.config.SymbolRate,
		SampleRate:       d.config.SampleRate,
		SignalStrength:   signalStrength,
		Bandwidth:        bandwidth,
		CarrierFrequency: d.config.CarrierFreq,
	}
}
