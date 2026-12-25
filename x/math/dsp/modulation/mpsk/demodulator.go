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
	agcFilter := agc.New(1.0, agcTimeConstant(cfg.SymbolRate()))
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
