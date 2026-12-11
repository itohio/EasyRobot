//go:generate go test -run TestGenerateTables -write .

// Package noise adds record and tape noise to a stereo stream in integer
// maths only: hiss, dust, pops (with cracks) and scratches. Samples are int32
// carrying 24-bit audio (-2^23 to 2^23-1); every add saturates at those
// limits; gains are Q15.
//
// # The model
//
// Pops are a step through a resonant filter whose frequency falls, with a
// sharp crack of band-limited noise; dust is a click (a spike and a short broadband noise burst, no resonance; SetBrightness sets it dull to bright), much quieter,
// with noise mixed into each tick and no pitch of its own; hiss
// is low-passed noise (tape) with a rumble (vinyl). Pops and dust are random
// events: parents arrive as a Poisson process, each with a random number of
// children in a short window (Neyman-Scott clustering), and each event draws
// a severity from a Weibull of the Care shape, a variant, a pitch, a polarity
// and a stereo offset. A scratch is a defect in the record that the needle
// hits once per revolution for as long as the effect is on: up to Count of
// them, each at its own place in the revolution, each the same hit every
// revolution (its own bank, pitch, stereo placement and the depth the level
// sets, spread from hit to hit by the depth variation). One lasts Length
// revolutions, fading over the Decay share of them, and the next takes over
// at once, so the record never goes quiet; the first hit is within a
// revolution of the effect starting. A scratch may lean from the radius by
// an angle: the hit then drifts by a fixed number of samples a revolution
// and is longer (1/cos) and softer (sqrt(cos)) than a square one.
// Pops (thump and crack separately) and dust play from one voice each: an
// event that starts while the previous one still sounds takes the voice over
// and cuts its tail, on purpose.
//
// # Rules for the audio core
//
// Process, Apply, SetLevel, SetMute and SetCap are the audio core's: the
// per-sample path has no float, no libm and no division, and allocates
// nothing. The sounds are precomputed into static banks and tables by
// `go generate` (the generator in tablegen_test.go uses float; its output is
// committed as tables_data.go and read, never written, with no start-up
// work); random numbers are an xorshift32, and timing is a countdown in
// samples. A precomputed pop or scratch hit is played back by a fixed-point
// phase step with linear interpolation. The constructors (New..., on the
// other core, once) allocate; nothing else does.
//
// # Settings
//
// One path: the New...Params functions (the other core: floating point, math)
// turn a setting into plain integers, and Apply stores them (the audio core:
// integers only). The constructors use the same two. Apply keeps only the
// clamps that stop an out-of-range word from breaking the arithmetic (table
// indices, Q15 overflow, an event a sample); rejecting a bad settings record
// is the loader's job. A muted effect's Process does nothing, and a Scratch
// that is not run (zero gain) is told how long it was not run with Skip, so
// its record keeps turning.
package noise

// LinkRate is the I2S sample rate the pedal runs at, and the rate the banks
// that are stored at "48 kHz" are stored at.
const LinkRate = 48000

// GenRate is the rate the noise generators run at: LinkRate. Construct the effects with this sample rate. Events, scratch periods
// and pop sweeps are in real time.
const GenRate = LinkRate

// FullScale is 2^23: the 24-bit audio range is -FullScale to FullScale-1.
const FullScale = 1 << 23

// Q15One is 1.0 in Q15.
const Q15One = 1 << 15

// Sat clamps x to the 24-bit range.
func Sat(x int32) int32 {
	if x > FullScale-1 {
		return FullScale - 1
	}
	if x < -FullScale {
		return -FullScale
	}
	return x
}

// AddSat adds two 24-bit samples, saturating.
func AddSat(a, b int32) int32 { return Sat(a + b) }

// Scale returns x times g, g in Q15 (0 to Q15One), without leaving 32 bits:
// x is split in a high and a low part, each multiplied on its own.
func Scale(x, g int32) int32 {
	return (x>>12)*g>>3 + (x&0xFFF)*g>>15
}

// Rand is an xorshift32 generator.
type Rand struct{ s uint32 }

// NewRand returns a generator seeded with seed. The seed is spread by a
// multiply and the first outputs are dropped: xorshift32 starts weakly from a
// small seed such as 1 or 3.
func NewRand(seed uint32) Rand {
	r := Rand{s: seed*2654435761 | 1}
	for range 16 {
		r.Next()
	}
	return r
}

// Next returns the next 32 random bits.
func (r *Rand) Next() uint32 {
	x := r.s
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	r.s = x
	return x
}

// White returns a signed 16-bit white noise sample.
func (r *Rand) White() int32 { return int32(int16(r.Next() >> 16)) }

// Effect adds its sound to a stereo block of 24-bit samples in place.
type Effect interface {
	// Process adds the effect's signal to l and r (the same length).
	Process(l, r []int32)
	// SetMute stops the effect from adding anything. Muting freezes its
	// random events; unmuting resumes them.
	SetMute(mute bool)
	// SetCap caps the peak of what the effect adds, 0 to FullScale-1.
	SetCap(max int32)
}

// Chain runs effects in order over the same block.
type Chain []Effect

// Process runs every effect in the chain.
func (c Chain) Process(l, r []int32) {
	for _, e := range c {
		e.Process(l, r)
	}
}

// gate holds what every effect shares: the mute and the peak cap.
type gate struct {
	mute bool
	max  int32
}

func newGate() gate { return gate{max: FullScale - 1} }

// SetMute implements Effect.
func (g *gate) SetMute(mute bool) { g.mute = mute }

// SetCap implements Effect.
func (g *gate) SetCap(peak int32) { g.max = min(max(peak, 0), FullScale-1) }

// limit caps v to the cap.
func (g *gate) limit(v int32) int32 {
	if v > g.max {
		return g.max
	}
	if v < -g.max {
		return -g.max
	}
	return v
}
