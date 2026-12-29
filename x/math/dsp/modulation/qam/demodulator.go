package qam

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

	agcFilter := agc.New(1.0, agcTimeConstant(cfg.SymbolRate()))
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
			written, _ := bitsWriter.Write(d.tmpSymbol[:])
			if written == 0 {
				break
			}
			totalBytes += written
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
//
// QualityStats.SNR is the SNR per symbol after integration, in dB; this is the convention for dsss and qam. It is 10*log10 of the power
// of the ideal constellation point over the mean squared distance of the integrated symbol from it, over the symbols decoded while the window had signal.
// It is not a per-sample SNR: a stream at per-sample SNR S reads S + 10*log10(samples per symbol) (384 samples per symbol: S + 25.8 dB). Measured on the roundtrip harness (16-QAM, 384 samples per
// symbol, 20 kHz carrier at 96 kHz, noise injected by test_utils.Transmit): it reads 29.9 to 31.6 dB above the SNR label test_utils gives, and the same
// offset at every label from 10 to 30 dB. The offset follows the length of the packet, not the SNR: 31.6 dB at 7 bytes, 31.2 at 33, 30.7 at 16 and 64,
// 30.1 at 128, 29.9 at 256, 30.1 at 512 and 30.0 to 30.1 at 1024 to 4096. The noise is seeded and only scaled between labels, so one packet length sees the
// same noise realisation at every label, which is why the offset does not move with the SNR. With other seeds (1 to 5) the 7-byte offset reads 30.0 to 31.6 dB
// and the 512-byte one 29.7 to 30.2 dB: the length trend is the scatter of a noise-power estimate made from one distance per symbol (14 symbols for
// 7 bytes), which narrows to about 30.0 dB over thousands. The label is 4.77 dB under the true per-sample SNR (the noise is uniform in +-sqrt(P), so its power is
// P/3), so the reported SNR is about 25.2 dB (long packets) to 26.9 dB (7 bytes) above the per-sample SNR; 10*log10(384) = 25.8 dB. Method: inject at label X,
// read the SNR reported once locked, subtract X; the 4.77 dB follows from the noise power (test_utils TestTransmitNoisePowerFollowsTheSNR) and was confirmed
// to 0.06 dB for dsss, not re-measured on this stream. The round-trip test asserts it against that expectation (test_utils.PerSymbolSNR).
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

// agcTimeConstant returns the AGC's time constant, in seconds, for symbols arriving at symbolRate Hz. The AGC smoothed each symbol's gain by
// alpha = min(0.001*symbolRate, 1) when its time constant was multiplied by the rate instead of being in seconds; this is the time constant that
// gives the same alpha now (0, instant, when that was 1), so the demodulator's behaviour is unchanged to float32 rounding (3e-6 in alpha) at every symbol rate
// except 634 to 992 Hz, where the old alpha (0.63 to 1) is not one an AGC time constant of under a sample can give: it is instant there.
func agcTimeConstant(symbolRate float32) float32 {
	alpha := 0.001 * symbolRate
	if !(alpha < 1) {
		return 0
	}
	return -1 / (symbolRate * math32.Log(1-alpha))
}
