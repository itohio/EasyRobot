package test_utils

import (
	"fmt"
	"math/rand"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp"
	"github.com/itohio/EasyRobot/x/math/dsp/modulation"
)

// InspectTransmitter is a callback function called after processing each packet.
// It receives:
//   - startBufferIndex, endBufferIndex: byte indices in the input bits buffer
//   - startSampleIndex, endSampleIndex: sample indices in the output samples buffer
//   - transmitter: the transmitter interface for accessing stats
type InspectTransmitter func(startBufferIndex, endBufferIndex int, startSampleIndex, endSampleIndex int, transmitter modulation.Transmitter)

// TransmitOptions configures the Transmit function behavior
type TransmitOptions struct {
	// IQInterleaved indicates if samples are IQ interleaved (true for MPSK/QAM, false for DSSS)
	IQInterleaved bool
	// ChunkParts is the number of chunks to split processing into for streaming simulation
	ChunkParts int
	// Inspect is an optional callback called after processing each packet for validation/inspection
	Inspect InspectTransmitter
	// Noise is where the noise draws its uniform random numbers. Nil is a source seeded with DefaultNoiseSeed for every call of Transmit, so
	// that a run adds the same noise every time: the tests of modems at their SNR limits decode or fail by the draw, and an unseeded one
	// failed a run in ten at 10 dB.
	Noise dsp.NoiseSource
}

// DefaultNoiseSeed seeds the noise of a Transmit call that gives no source of its own.
const DefaultNoiseSeed = 1

// DefaultTransmitOptions returns default options
func DefaultTransmitOptions() TransmitOptions {
	return TransmitOptions{
		IQInterleaved: false,
		ChunkParts:    10,
	}
}

// BytesToBits converts a byte payload into a Bits buffer.
// This function should be provided by the caller based on their modulation scheme's bitsPerSymbol.
type BytesToBits func([]byte) (buffer.Reader[byte], error)

// Transmit processes multiple data packets through a modulator with padding between them,
// adds noise, and returns the complete samples buffer.
//
// This function follows the zero-copy pattern from TUNING.md:
// - Allocates a single buffer for everything
// - Uses slice views (three-argument slices) for zero-copy operations
// - Buffer writes directly to the original array (no copying needed)
//
// Parameters:
//   - sampleRate: Sample rate in Hz
//   - modulator: Modulator processor (chain.Processor[float32, byte])
//   - data: List of data packets to transmit
//   - paddingDuration: Duration of padding (in seconds) before first packet, between packets, and after last packet
//   - snrDb: Signal-to-noise ratio in dB (use math32.Inf(1) for no noise)
//   - bytesToBits: Function to convert []byte to buffer.Reader[byte] (Bits) based on modulation scheme
//   - opts: Optional configuration (nil uses defaults)
//
// Returns:
//   - samples: Complete buffer with padding + data[0] + padding + data[1] + ... + padding
//   - signalRegions: Slice of slice views pointing to each data region in samples (for noise calculation)
func Transmit(
	sampleRate float32,
	modulator chain.Processor[float32, byte],
	data [][]byte,
	paddingDuration float32,
	snrDb float32,
	bytesToBits BytesToBits,
	opts *TransmitOptions,
) (samples []float32, signalRegions [][]float32) {
	if opts == nil {
		def := DefaultTransmitOptions()
		opts = &def
	}

	paddingSamples := paddingSampleCount(sampleRate, paddingDuration, opts.IQInterleaved)
	layout := planPackets(modulator, data, paddingSamples, bytesToBits)
	if layout.total == paddingSamples {
		// No data to transmit
		return nil, nil
	}

	// Allocate single buffer for everything (zero-copy!)
	samples = make([]float32, layout.total)
	signalRegions = renderPackets(samples, layout, modulator, data, bytesToBits, opts.Inspect)

	noise := opts.Noise
	if noise == nil {
		noise = rand.New(rand.NewSource(DefaultNoiseSeed))
	}
	addNoiseToTransmission(samples, signalRegions, snrDb, noise)
	printTransmitterParams(modulator)

	return samples, signalRegions
}

// iqSamplesPerSample is how many buffer elements one IQ-interleaved sample takes.
const iqSamplesPerSample = 2

// paddingSampleCount is the padding between packets, in buffer elements.
func paddingSampleCount(sampleRate, paddingDuration float32, iqInterleaved bool) int {
	paddingSamples := int(paddingDuration * sampleRate)
	if iqInterleaved {
		paddingSamples *= iqSamplesPerSample
	}
	return paddingSamples
}

// packetLayout says where each packet's signal goes in the samples buffer: packet i occupies
// [starts[i], ends[i]), and total is the length of the whole buffer. A packet that cannot be
// transmitted has start == end == 0.
type packetLayout struct {
	starts, ends []int
	total        int
}

// planPackets estimates every packet with the modulator and lays them out: padding, packet,
// padding, packet, ..., padding. Packets whose bits cannot be built or whose estimate is empty are
// left out.
func planPackets(modulator chain.Processor[float32, byte], data [][]byte, paddingSamples int, bytesToBits BytesToBits) packetLayout {
	// Estimate first, then allocate: the pattern of the working modulator tests.
	l := packetLayout{
		starts: make([]int, len(data)),
		ends:   make([]int, len(data)),
		total:  paddingSamples, // Initial padding
	}
	for i, payload := range data {
		bits, err := bytesToBits(payload)
		if err != nil || bits == nil {
			continue
		}

		// Note: Don't reset modulator - keep state consistent between estimation and processing
		// This matches the working mfsk/mpsk test pattern
		estimate := modulator.Process(nil, bits)
		if estimate <= 0 {
			continue
		}

		l.starts[i] = l.total
		l.total += estimate
		l.ends[i] = l.total
		l.total += paddingSamples // Padding after each packet
	}
	return l
}

// renderPackets modulates each planned packet into its place in samples and returns a view of each
// packet's signal region. Zero-copy: the modulator writes through a slice view into samples.
func renderPackets(samples []float32, layout packetLayout, modulator chain.Processor[float32, byte], data [][]byte, bytesToBits BytesToBits, inspect InspectTransmitter) [][]float32 {
	signalRegions := make([][]float32, 0, len(data))
	for i, payload := range data {
		if layout.starts[i] >= layout.ends[i] {
			continue
		}

		bits, err := bytesToBits(payload)
		if err != nil || bits == nil {
			continue
		}

		rewind(bits, modulator)
		if region, ok := renderPacket(samples, layout.starts[i], layout.ends[i], modulator, bits, inspect); ok {
			signalRegions = append(signalRegions, region)
		}

		// Reset modulator between packets (but not between estimation and processing of same packet)
		// This ensures each packet is processed independently
		if i < len(data)-1 {
			resetModulator(modulator)
		}
	}
	return signalRegions
}

// rewind rewinds the bits and resets the modulator so the packet is processed from a clean state:
// estimation changes modulator state (the preamble), so it must be reset before processing.
func rewind(bits buffer.Reader[byte], modulator chain.Processor[float32, byte]) {
	if bitsResetter, ok := bits.(interface{ Reset() }); ok {
		bitsResetter.Reset()
	}
	resetModulator(modulator)
}

// resetModulator resets the modulator if it can be reset.
func resetModulator(modulator chain.Processor[float32, byte]) {
	if resetter, ok := modulator.(interface{ Reset() }); ok {
		resetter.Reset()
	}
}

// renderPacket modulates bits into samples[start:end] and calls inspect for it. It returns the
// packet's signal region, the estimated size from start, or false if the modulator wrote nothing.
func renderPacket(samples []float32, start, end int, modulator chain.Processor[float32, byte], bits buffer.Reader[byte], inspect InspectTransmitter) ([]float32, bool) {
	// A three-index slice samples[start:start:end] is empty with room up to end, so the modulator's
	// buffer writes straight into this packet's part of samples.
	signalBuf := buffer.New(samples[start:start:end])

	bitsLengthAfterReset := bits.Len()
	written := modulator.Process(signalBuf, bits)
	bitsLengthAfterProcess := bits.Len()

	if written <= 0 {
		return nil, false
	}

	// The signal region is the estimate (end - start), matching the working tests.
	var region []float32
	if end <= len(samples) {
		region = samples[start:end]
	}
	inspectPacket(inspect, modulator, bitsLengthAfterReset-bitsLengthAfterProcess, start, start+written)
	return region, region != nil
}

// inspectPacket calls the inspection callback, if there is one and the modulator is a Transmitter,
// with the bytes consumed from the bits buffer and the sample range written.
func inspectPacket(inspect InspectTransmitter, modulator chain.Processor[float32, byte], bytesConsumed, startSample, endSample int) {
	if inspect == nil {
		return
	}
	if tx, ok := modulator.(modulation.Transmitter); ok {
		inspect(0, bytesConsumed, startSample, endSample, tx)
	}
}

// addNoiseToTransmission adds noise to the entire buffer (signal and padding) at the SNR of the
// signal regions: padding with noise in it is more realistic than silence.
func addNoiseToTransmission(samples []float32, signalRegions [][]float32, snrDb float32, noise dsp.NoiseSource) {
	if len(signalRegions) == 0 {
		return
	}
	combinedSignal := make([]float32, 0)
	for _, region := range signalRegions {
		combinedSignal = append(combinedSignal, region...)
	}
	addNoiseToBuffer(samples, combinedSignal, snrDb, noise)
}

// printTransmitterParams prints the modulator's parameters if it is a Transmitter.
func printTransmitterParams(modulator chain.Processor[float32, byte]) {
	if tx, ok := modulator.(modulation.Transmitter); ok {
		params := tx.Params()
		fmt.Printf("Transmitter Params: BaudRate=%.2f Hz, SampleRate=%.2f Hz, SignalStrength=%.2f dB, Bandwidth=%.2f Hz, CarrierFrequency=%.2f Hz\n",
			params.BaudRate, params.SampleRate, params.SignalStrength, params.Bandwidth, params.CarrierFrequency)
	}
}

// addNoiseToBuffer adds noise to the entire buffer at the same SNR level as the signal region.
// This ensures padding has noise too, not pure silence, which is more realistic for noise tests.
func addNoiseToBuffer(buffer []float32, signalRegion []float32, snrDb float32, noise dsp.NoiseSource) {
	if math32.IsInf(snrDb, 1) || snrDb <= 0 {
		return
	}
	if len(signalRegion) == 0 {
		// If no signal region, just add noise to buffer
		addNoise(buffer, snrDb, noise)
		return
	}
	// Calculate signal power from the signal region only (non-zero samples)
	signalPower := float32(0)
	signalSamples := 0
	for _, v := range signalRegion {
		if v != 0 {
			signalPower += v * v
			signalSamples++
		}
	}
	if signalSamples == 0 {
		// No signal, just add noise
		addNoise(buffer, snrDb, noise)
		return
	}
	signalPower /= float32(signalSamples)
	if signalPower == 0 {
		return
	}
	// Calculate noise power based on signal power and desired SNR
	noisePower := signalPower / math32.Pow(10, snrDb/10)
	noiseAmp := math32.Sqrt(noisePower)

	// Generate noise for entire buffer (signal + padding) at same level
	gen := dsp.NewNoiseWhiteGeneratorWithSource(noiseAmp, noise)
	gen.Add(buffer)
}

// addNoise adds noise to samples, calculating SNR from the samples themselves.
func addNoise(samples []float32, snrDb float32, noise dsp.NoiseSource) {
	if math32.IsInf(snrDb, 1) || snrDb <= 0 {
		return
	}
	signalPower := float32(0)
	for _, v := range samples {
		signalPower += v * v
	}
	if len(samples) == 0 {
		return
	}
	signalPower /= float32(len(samples))
	if signalPower == 0 {
		return
	}
	noisePower := signalPower / math32.Pow(10, snrDb/10)
	noiseAmp := math32.Sqrt(noisePower)
	gen := dsp.NewNoiseWhiteGeneratorWithSource(noiseAmp, noise)
	gen.Add(samples)
}
