package devices

import "fmt"

// I2S is a full-duplex stereo audio port: it receives from an I2S converter
// (ADC) and transmits to another (DAC) at the same time, on one shared clock.
//
// Samples travel in blocks of BlockFrames frames. A frame is two 32-bit slot
// words, left then right, each holding a 24-bit sample in its top 24 bits.
// I2SUnpack and I2SPack convert between slot words and int32 samples.
//
// The port runs by itself once started: if the caller is late the transmitter
// repeats the block it has, it never stops the clock. Overruns reports how
// often that happened.
type I2S interface {
	// Configure sets the sample rate and block size. It must be called while
	// the port is stopped.
	Configure(cfg I2SConfig) error
	// Start begins clocking and transferring. The first received block holds
	// no valid audio (the converter is still synchronising); drop it.
	Start() error
	// Stop halts the clocks and the transfers.
	Stop() error
	// Next blocks until the next received block is complete. rx is the block
	// just received and tx is the block to fill for transmission, each
	// BlockFrames*2 words; both are valid until the following call to Next.
	// The transmitter plays tx right after the block now in flight, so tx
	// must be written, whole, before that block ends: a little earlier, by
	// the depth of the port's transmit FIFO. A word not rewritten in time is
	// played again as it was two blocks ago. The port documents its figure.
	Next() (rx, tx []uint32)
	// Overruns counts blocks the caller skipped because it was too slow.
	Overruns() uint32
}

// I2S limits and defaults.
const (
	// I2SSlotBits is the width of one channel slot.
	I2SSlotBits = 32
	// I2SSampleBits is the sample width inside a slot.
	I2SSampleBits = 24
	// I2SMaxBlockFrames is the largest block, in frames, a port accepts.
	I2SMaxBlockFrames = 128
	// I2SDefaultSampleRate is the rate of DefaultI2SConfig.
	I2SDefaultSampleRate = 48000
	// I2SDefaultBlockFrames is the block size of DefaultI2SConfig.
	I2SDefaultBlockFrames = 64
)

// I2SConfig configures an I2S port.
type I2SConfig struct {
	// SampleRate is the frame rate in Hz, the converters' fs.
	SampleRate uint32
	// BlockFrames is the number of frames per block, 1 to I2SMaxBlockFrames.
	// The latency of a pass-through is about two blocks.
	BlockFrames int
	// RXFormat is the format the converter sends the received data in. The
	// zero value is I2S, which the port reads natively. I2SLeftJustified
	// makes the port realign the words in software (I2SRealignLeftJustified);
	// it exists for the lofi pedal's PCM1802 board, whose FMT0 pin is open
	// (left-justified): with FMT0 strapped high the converter sends I2S, this
	// option and the realignment go away. That strap is for the board's owner
	// to decide, and has not been made.
	RXFormat I2SFormat
}

// I2SFormat is the framing of a converter's serial data.
type I2SFormat uint8

const (
	// I2SStandard is Philips I2S: LRCK low is the left channel and the MSB
	// comes one BCK after the LRCK edge.
	I2SStandard I2SFormat = iota
	// I2SLeftJustified has the MSB on the LRCK edge and LRCK high is the left
	// channel (a PCM1802 with FMT1:0 = 00). The port samples I2S-timed, one
	// BCK late, so it needs I2SRealignLeftJustified for this format.
	I2SLeftJustified
)

// DefaultI2SConfig returns 48 kHz with 64-frame blocks.
func DefaultI2SConfig() I2SConfig {
	return I2SConfig{SampleRate: I2SDefaultSampleRate, BlockFrames: I2SDefaultBlockFrames}
}

// Validate reports whether the configuration can be used.
func (c I2SConfig) Validate() error {
	if c.SampleRate == 0 {
		return fmt.Errorf("i2s: sample rate 0: %w", ErrInvalidValue)
	}
	if c.BlockFrames < 1 || c.BlockFrames > I2SMaxBlockFrames {
		return fmt.Errorf("i2s: block of %d frames, want 1 to %d: %w", c.BlockFrames, I2SMaxBlockFrames, ErrInvalidValue)
	}
	if c.RXFormat > I2SLeftJustified {
		return fmt.Errorf("i2s: receive format %d: %w", c.RXFormat, ErrInvalidValue)
	}
	return nil
}
