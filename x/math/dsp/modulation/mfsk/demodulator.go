package mfsk

import (
	"io"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
	"github.com/itohio/EasyRobot/x/math/filter/pll"
)

var (
	_ chain.Processor[byte, float32] = (*Demodulator)(nil)
	_ modulation.Receiver            = (*Demodulator)(nil)
)

// Demodulator turns M-FSK samples into symbols: it takes SamplesPerSymbol samples at a time, gates on energy, finds the
// strongest tone, tracks the carrier and the preamble, and writes the tone index of each payload symbol. It implements
// chain.Processor and modulation.Receiver. Not safe for concurrent use.
type Demodulator struct {
	cfg   Config
	tones toneTable

	fifo     []float32
	buffered int
	readBuf  []float32

	active         bool
	preambleCount  int
	preambleErrors int
	silenceCount   int

	pllLoop   *pll.Loop
	targetSNR float32 // Target SNR for threshold calculation

	tmpSymbol [1]byte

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

	// SNR tracking
	signalPowerSum float32 // Sum of signal power (tone magnitudes)
	noisePowerSum  float32 // Sum of noise power (error between detected and ideal)
	snrSampleCount int     // Number of samples used for SNR calculation
}

// NewDemodulator returns a Demodulator for cfg, or the error from cfg.Validate.
func NewDemodulator(cfg Config) (*Demodulator, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	d := &Demodulator{
		cfg:       cfg,
		tones:     newToneTable(cfg),
		fifo:      make([]float32, cfg.SamplesPerSymbol*2),
		pllLoop:   pll.NewFromLoopBandwidth(cfg.LoopBandwidth, cfg.SymbolRate(), cfg.LoopDamping),
		targetSNR: 25.0, // Default target SNR for threshold calculation
	}
	return d, nil
}

// Process reads samples from src and writes decoded symbols to dst. A window with no signal, a preamble symbol, or a
// tone too weak or ambiguous writes nothing. dst must be a buffer.BitsWriter with BitsLength equal to the
// configuration's BitsPerSymbol, or it returns 0. With a nil dst it writes nothing and returns an estimate: the symbols
// src holds times BitsPerSymbol over 8. Samples short of a whole symbol stay buffered for the next call.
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
	for {
		for d.buffered < d.cfg.SamplesPerSymbol && !sourceDone {
			needed := d.cfg.SamplesPerSymbol - d.buffered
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

		if d.buffered < d.cfg.SamplesPerSymbol {
			break
		}

		symbol := d.decodeSymbol(d.fifo[:d.cfg.SamplesPerSymbol])
		// Track total samples processed
		d.totalSamplesProcessed += d.cfg.SamplesPerSymbol
		if symbol >= 0 {
			d.tmpSymbol[0] = byte(symbol)
			writtenBits, _ := bitsWriter.Write(d.tmpSymbol[:])
			if writtenBits == 0 {
				break
			}
			totalBytes += writtenBits / d.cfg.BitsPerSymbol
		}

		// Advance buffer by one symbol period
		// Copy remaining samples (from SamplesPerSymbol to end) to beginning
		remaining := d.buffered - d.cfg.SamplesPerSymbol
		if remaining > 0 {
			copy(d.fifo, d.fifo[d.cfg.SamplesPerSymbol:d.buffered])
		}
		d.buffered = remaining
	}

	return totalBytes
}

func (d *Demodulator) estimateBytes(src buffer.Reader[float32]) int {
	if src == nil {
		return 0
	}
	length := src.Len()
	if length <= 0 {
		return 0
	}
	symbols := length / d.cfg.SamplesPerSymbol
	return symbols * d.cfg.BitsPerSymbol / 8
}

// Reset drops the buffered samples, the lock, preamble and silence state and the PLL, and zeroes the statistics. The
// configuration is kept.
func (d *Demodulator) Reset() {
	d.buffered = 0
	d.active = false
	d.preambleCount = 0
	d.preambleErrors = 0
	d.silenceCount = 0
	if d.pllLoop != nil {
		d.pllLoop.Reset()
	}

	// Reset statistics
	d.totalSamplesProcessed = 0
	d.transmissionStartIdx = 0
	d.transmissionEndIdx = 0
	d.preambleStartIdx = 0
	d.packetStartIdx = 0
	d.lockAcquiredIdx = 0
	d.lockLostIdx = 0
	d.lockCount = 0
	d.unlockCount = 0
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

	// Calculate signal strength from tone magnitudes (more accurate for MFSK)
	// Use average signal power from SNR tracking
	if d.snrSampleCount > 0 {
		avgSignalPower := d.signalPowerSum / float32(d.snrSampleCount)
		if avgSignalPower > 0 {
			// Signal strength in dB: 10*log10(power) for power signals
			// For amplitude signals, use 20*log10(amplitude)
			// Since we have power, use 10*log10
			stats.SignalStrength = 10.0 * math32.Log10(avgSignalPower)
		}
	} else if d.rawSignalCount > 0 {
		// Fallback to raw signal magnitude
		avgMagnitude := d.rawSignalSum / float32(d.rawSignalCount)
		power := avgMagnitude * avgMagnitude
		if power > 0 {
			stats.SignalStrength = 10.0 * math32.Log10(power)
		}
	}

	return stats
}

// Transmission implements modulation.Receiver.
func (d *Demodulator) Transmission() modulation.TransmissionStats {
	isLocked := d.active && d.preambleCount >= d.cfg.PreambleLength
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
