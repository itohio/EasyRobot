package mask

import (
	"io"
	"log"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation/internal"
)

var (
	_ chain.Processor[byte, float32] = (*Demodulator)(nil)
	_ modulation.Receiver            = (*Demodulator)(nil)
)

// Demodulator converts M-ASK samples back to symbols.
type Demodulator struct {
	cfg   Config
	table amplitudeTable

	fifo     []float32
	buffered int
	readBuf  []float32

	// Transmission detection
	active           bool
	preambleDetected bool
	preambleProgress int
	silenceCount     int
	zeroSymbolCount  int // Consecutive zero symbols for lock loss detection
	lockLost         bool
	targetSNR        float32 // Target SNR for threshold calculation

	// AGC (Amplitude normalization)
	agcGain      float32
	agcReference float32   // Measured from preamble (max level)
	agcMinLevel  float32   // Minimum level from preamble
	agcMaxLevel  float32   // Maximum level from preamble
	agcSamples   []float32 // Store preamble samples for min/max calculation

	// Carrier recovery (for coherent mode)
	carrier dsp.CosineGenerator

	tmpSymbol [1]byte

	// Debug logging
	debugLogging bool
	symbolIndex  int // Track symbol index for debug output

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

	// Power tracking using single PowerTracker with EMA snapshots
	powerTracker internal.PowerTracker[float32]
	// EMA snapshots taken at different events
	backgroundEMASnapshot float32 // EMA snapshot during silence/background
	signalEMASnapshot     float32 // EMA snapshot during active transmission
}

// NewDemodulator builds a streaming demodulator instance.
func NewDemodulator(cfg Config) (*Demodulator, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	// Calculate alpha for EMA decay of ~200 symbols
	// EMA effective length ≈ 2/alpha - 1, so alpha ≈ 2/(200+1) ≈ 0.01
	// Using slightly lower alpha for longer memory: 0.005 ≈ 400 symbol memory
	alpha := float32(0.005) // Decay factor for ~400 symbol memory (at least 200)
	d := &Demodulator{
		cfg:                   cfg,
		table:                 newAmplitudeTable(cfg),
		fifo:                  make([]float32, cfg.SamplesPerSymbol*2),
		carrier:               dsp.NewCosineGenerator(cfg.SampleRate, cfg.CarrierHz, 1.0, 0.0),
		agcGain:               1.0,
		agcReference:          1.0,
		agcMinLevel:           0.0,
		agcMaxLevel:           1.0,
		targetSNR:             35.0, // Default target SNR for threshold calculation (higher for M-ASK)
		powerTracker:          internal.NewPowerTracker[float32](alpha),
		backgroundEMASnapshot: 0,
		signalEMASnapshot:     0,
	}
	// Preamble is always required for normalization, so always allocate AGC samples buffer
	d.agcSamples = make([]float32, 0, cfg.PreambleLength)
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

func (d *Demodulator) envelopeDetectionPassband(samples []float32) float32 {
	// For passband M-ASK, extract envelope using peak-to-peak detection
	// Signal is: A * envelope(t) * cos(2πfc*t)
	// Peak-to-peak over a symbol period gives us approximately 2*A*envelope
	var maxVal, minVal float32
	if len(samples) == 0 {
		return 0
	}
	maxVal = samples[0]
	minVal = samples[0]
	for _, s := range samples {
		if s > maxVal {
			maxVal = s
		}
		if s < minVal {
			minVal = s
		}
	}
	// Peak-to-peak gives us approximately 2*amplitude for carrier
	pp := maxVal - minVal
	amplitude := pp / 2.0
	// Fallback to RMS if peak-to-peak is too small
	if amplitude < 0.01 {
		amplitude = envelopeDetection(samples) * 1.414 // Scale RMS to approximate amplitude
	}
	return amplitude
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
	// Subtract preamble symbols
	if d.cfg.PreambleLength > 0 {
		if symbols > d.cfg.PreambleLength {
			symbols -= d.cfg.PreambleLength
		} else {
			symbols = 0
		}
	}
	return symbols * d.cfg.BitsPerSymbol / 8
}

// resetLock resets lock-related state (called when lock is lost)
func (d *Demodulator) resetLock() {
	// Track transmission end
	if d.active && d.transmissionEndIdx == 0 {
		d.transmissionEndIdx = d.totalSamplesProcessed
	}
	d.active = false
	d.preambleDetected = false
	d.preambleProgress = 0
	d.silenceCount = 0
	d.zeroSymbolCount = 0
	d.lockLost = false
	d.symbolIndex = 0
	d.agcGain = 1.0
	d.agcReference = 1.0
	// Don't reset power tracker on lock loss - keep tracking for continuous measurements
	// Don't reset signal/background snapshots - preserve them for quality reporting
	// Even after lock loss, we want to report the last known signal quality
	d.agcMinLevel = 0.0
	d.agcMaxLevel = 1.0
	if d.agcSamples != nil {
		d.agcSamples = d.agcSamples[:0] // Reset but keep capacity
	}
	d.carrier = dsp.NewCosineGenerator(d.cfg.SampleRate, d.cfg.CarrierHz, 1.0, 0.0)
}

// Reset clears internal state.
func (d *Demodulator) Reset() {
	d.buffered = 0
	d.resetLock()
	d.symbolIndex = 0
	d.debugLogging = false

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
	d.rawSignalSum = 0
	d.rawSignalCount = 0
	d.powerTracker.Reset()
	d.backgroundEMASnapshot = 0
	d.signalEMASnapshot = 0
}

// SetDebugLogging enables or disables debug logging for amplitude detection
func (d *Demodulator) SetDebugLogging(enabled bool) {
	d.debugLogging = enabled
}

// logAmplitudeDebug logs amplitude information including level differences and noise impact
func (d *Demodulator) logAmplitudeDebug(symbolIdx int, rawAmplitude, normalizedAmplitude, energy float32) {
	// Calculate symbol level differences
	levels := d.table.levels
	if len(levels) < 2 {
		return
	}

	// Find nearest level to normalized amplitude
	nearestIdx := quantizeAmplitude(normalizedAmplitude, levels)
	var levelDistance float32 = 1000.0
	if nearestIdx >= 0 && nearestIdx < len(levels) {
		levelDistance = math32.Abs(normalizedAmplitude - levels[nearestIdx])
	}

	// Calculate minimum symbol distance (spacing between adjacent levels)
	minSymbolDistance := float32(1000.0)
	for i := 1; i < len(levels); i++ {
		dist := levels[i] - levels[i-1]
		if dist < minSymbolDistance && dist > 0 {
			minSymbolDistance = dist
		}
	}

	log.Printf("[SYMBOL %d] raw_amp=%.6f norm_amp=%.6f energy=%.6f nearest_level_idx=%d level_distance=%.6f min_symbol_dist=%.6f",
		symbolIdx, rawAmplitude, normalizedAmplitude, energy, nearestIdx, levelDistance, minSymbolDistance)

	// Log if noise is comparable to symbol distance
	if minSymbolDistance > 0 && minSymbolDistance < 1000.0 {
		noiseRatio := levelDistance / minSymbolDistance
		if noiseRatio > 0.5 {
			log.Printf("[SYMBOL %d] WARNING: level_distance=%.6f is %.1f%% of min_symbol_dist=%.6f (noise may cause errors)",
				symbolIdx, levelDistance, noiseRatio*100, minSymbolDistance)
		}
	}
}

// logSymbolQuantization logs quantization details including level differences
func (d *Demodulator) logSymbolQuantization(symbolIdx int, normalizedAmplitude float32, quantizedSymbol int, levels []float32) {
	if quantizedSymbol < 0 || quantizedSymbol >= len(levels) {
		return
	}

	expectedLevel := levels[quantizedSymbol]
	quantizationError := math32.Abs(normalizedAmplitude - expectedLevel)

	// Calculate distances to adjacent levels
	var distToLower, distToUpper float32 = 1000.0, 1000.0
	if quantizedSymbol > 0 {
		distToLower = math32.Abs(normalizedAmplitude - levels[quantizedSymbol-1])
	}
	if quantizedSymbol < len(levels)-1 {
		distToUpper = math32.Abs(normalizedAmplitude - levels[quantizedSymbol+1])
	}

	log.Printf("[SYMBOL %d] quantized: symbol=%d expected_level=%.6f quantization_error=%.6f dist_to_lower=%.6f dist_to_upper=%.6f",
		symbolIdx, quantizedSymbol, expectedLevel, quantizationError, distToLower, distToUpper)

	// Log level differences for all levels once at the start
	if symbolIdx == 0 {
		log.Printf("[LEVELS] Constellation levels and distances:")
		for i := 0; i < len(levels); i++ {
			var nextDist float32 = 0
			if i < len(levels)-1 {
				nextDist = levels[i+1] - levels[i]
			}
			log.Printf("[LEVELS] level[%d]=%.6f (next_distance=%.6f)", i, levels[i], nextDist)
		}
	}
}
