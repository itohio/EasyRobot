// Package i2s is a full-duplex I2S peripheral: it makes the bit and word clocks (and the master clock a converter
// asks for), sends stereo audio to a DAC and receives it from an ADC, in blocks, with no CPU work per sample. It
// knows nothing about any converter chip: a chip device (x/devices/pcm1802, x/devices/pcm5102a) tells the
// peripheral its data pin, its framing and the master clock it needs, and the peripheral does the rest.
//
// # Frames and blocks
//
// A frame is two 32-bit slot words, left then right, each holding a 24-bit two's-complement sample in its top 24
// bits (Pack, Unpack, Split and Join convert). A block is Config.BlockFrames frames. The peripheral owns two
// receive and two transmit buffers (the two halves of a ping-pong), allocated once; Take hands out one half of each
// at a time and Release gives it back. A half is never out twice, and releasing one that is not out is an error.
// Nothing is allocated after Configure.
//
// # Clocks
//
// MCLK, BCK and LRCK are integer divisions of one clock: the state machine clock, which is the system clock divided
// by an integer, runs a fixed number of cycles per bit clock period (8 in the port's programs), 64 bit clock periods
// a frame, and the master clock period is a quarter of the bit clock period, so MCLK is 256 fs, BCK 64 fs and LRCK fs
// exactly. The port does not own the system clock (package sysclock sets it; package sysfreq, which only reads, tells the port what it is): Configure reads it and derives the divider
// from it for Config.SampleRate, or refuses; the sample rate is what that divider makes, reported as SampleRate, never assumed.
package i2s

import (
	"errors"
	"fmt"

	"github.com/itohio/EasyRobot/x/devices"
)

// Limits of the peripheral.
const (
	// SlotBits is the width of one channel slot.
	SlotBits = 32
	// SampleBits is the sample width inside a slot.
	SampleBits = 24
	// MaxBlockFrames is the largest block, in frames, the peripheral accepts.
	MaxBlockFrames = 128
	// MCLKRatio is the only master clock ratio the peripheral makes: MCLK = 256 fs.
	MCLKRatio = 256
)

// Pin is a GPIO number. NoPin means "none".
type Pin uint8

// NoPin is the absence of a pin.
const NoPin Pin = 0xFF

// Format is the framing of a serial data line against LRCK.
type Format uint8

const (
	// Philips is I2S: LRCK low is the left channel and the first (most significant) bit follows the LRCK edge by
	// one BCK. It is the zero value.
	Philips Format = iota
	// LeftJustified has the most significant bit on the LRCK edge and LRCK high for the left channel.
	LeftJustified
)

// String returns "I2S" or "left-justified", and "format?" for an unknown Format.
func (f Format) String() string {
	switch f {
	case Philips:
		return "I2S"
	case LeftJustified:
		return "left-justified"
	}
	return "format?"
}

// RXLine is what a receiving chip tells the peripheral about its pins and its data output.
type RXLine struct {
	Pin    Pin    // the chip's data output, an input of the peripheral
	Format Format // how the chip frames it
	// MCLK is the master clock the chip needs, as a multiple of fs: 0 for none, MCLKRatio for 256 fs. MCLKPin is the pin the chip's
	// master clock input is wired to; the peripheral drives it.
	MCLK    int
	MCLKPin Pin
}

// TXLine is what a transmitting chip tells the peripheral about its pins and its data input.
type TXLine struct {
	Pin     Pin    // the chip's data input, an output of the peripheral
	Format  Format // how the chip expects it framed
	MCLK    int    // as RXLine.MCLK
	MCLKPin Pin    // as RXLine.MCLKPin
}

// Lines is what a chip device sees of a peripheral: where to declare its data line.
type Lines interface {
	// SetRX declares the receive line. Declare before Configure.
	SetRX(RXLine) error
	// SetTX declares the transmit line. Declare before Configure.
	SetTX(TXLine) error
}

// Config is the stream the peripheral runs.
type Config struct {
	// SampleRate is the frame rate asked for, in Hz. The port makes the nearest rate an integer divider of the system clock gives (Clock.FSHz,
	// and the port's SampleRate method), or Configure refuses when that is further than MaxErrorPPM from this.
	SampleRate uint32
	// MaxErrorPPM is how far the rate the port makes may be from SampleRate, in parts per million. It is the user's choice, not a rule of the
	// port: how precise a clock the program needs depends on what it is for. Pick one of MaxErrorExact, MaxErrorAudio and MaxErrorLoose, or
	// any other number. Configure refuses a rate further than this from SampleRate, and the port's SampleRate method reports the rate it
	// actually makes, whatever the choice (read it back; do not assume the rate asked for).
	//
	// On the RP2040 the rate is the system clock over an integer divider (Clock.FSHz), so the choice decides which system clocks are usable
	// for 48 kHz: MaxErrorExact only 196.608 MHz (8 x 24.576 MHz, a clock no sysclock plan makes), MaxErrorAudio the owner's 196.8 MHz
	// (+976 ppm) but not TinyGo's 200 MHz (+17,252 ppm), which only MaxErrorLoose takes. On the ESP with TinyGo's machine.I2S the divider has
	// a fractional part, and 44.1 and 48 kHz come out exact (0 ppm) from its 160 MHz source, so every choice takes them; other rates get the
	// nearest fraction.
	MaxErrorPPM uint32
	// BlockFrames is the frames in a block, 1 to MaxBlockFrames. A pass-through's latency is about two blocks.
	BlockFrames int
}

// The named precision choices for Config.MaxErrorPPM. A parts-per-million error e is a pitch error of 1200 x log2(1 + e/1e6) cents.
const (
	// MaxErrorExact refuses any rate that is not exactly the one asked for.
	MaxErrorExact = 0
	// MaxErrorAudio is 2,000 ppm, 1200 x log2(1.002) = 3.46 cents: below what a listener hears as out of tune, and what the examples use.
	MaxErrorAudio = 2000
	// MaxErrorLoose is 20,000 ppm, 1200 x log2(1.02) = 34.3 cents (a third of a semitone), for a program whose pitch does not matter (noise,
	// a monitor, a meter) and that wants to keep TinyGo's own 200 MHz system clock: 48 kHz at 200 MHz is +17,252 ppm, 29.6 cents.
	MaxErrorLoose = 20000
)

// DefaultConfig is 48 kHz within MaxErrorAudio (2,000 ppm) in 64-frame blocks. The system clock is not the port's: the program sets it first (package
// sysclock) and Configure derives the divider from what it reads; at 196.8 MHz that is divider 8, 48,046.875 Hz (+976 ppm), and at TinyGo's
// 200 MHz it is refused (divider 8 makes 48,828.125 Hz).
func DefaultConfig() Config {
	return Config{SampleRate: 48000, MaxErrorPPM: MaxErrorAudio, BlockFrames: 64}
}

// Validate reports whether the configuration can be used.
func (c Config) Validate() error {
	if c.SampleRate == 0 {
		return fmt.Errorf("i2s: no sample rate asked for: %w", devices.ErrInvalidValue)
	}
	if c.BlockFrames < 1 || c.BlockFrames > MaxBlockFrames {
		return fmt.Errorf("i2s: block of %d frames, want 1 to %d: %w", c.BlockFrames, MaxBlockFrames, devices.ErrInvalidValue)
	}
	return nil
}

// Block is one half of the ping-pong, handed out by Take: the words just received, and the words to send, both
// BlockFrames*2 long. RX and TX are the peripheral's own buffers: they are yours until Release and no longer.
type Block struct {
	RX, TX []uint32
	// Seq counts the blocks since Start. A jump of more than one between two Takes is blocks skipped.
	Seq uint32
}

// Errors of the hand-out.
var (
	// ErrBlockHeld is returned by Take when the previous block has not been released.
	ErrBlockHeld = errors.New("i2s: a block is still held: release it first")
	// ErrNotHeld is returned by Release for a block that is not out: released twice, never taken, or a copy of an
	// old block.
	ErrNotHeld = errors.New("i2s: released a block that is not held")
)
