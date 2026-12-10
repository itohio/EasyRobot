// Package noise adds record and tape noise to a stereo stream in integer
// maths only: hiss, dust, pops and scratches. Samples are int32 carrying 24-bit
// audio (-2^23 to 2^23-1); every add saturates at those limits; gains are Q15.
//
// The per-sample path has no float, no libm and no division, and allocates
// nothing: the sounds are precomputed into static banks and tables when the
// package is built, by `go generate` (the generator in tablegen_test.go uses
// float; its output is committed as tables_data_*.go), the random
// numbers are an xorshift32, and timing is a countdown in samples. A
// precomputed pop or scratch hit is played back by a fixed-point phase step
// with linear interpolation.
//
// The model is the owner's: pops are a step through a resonant filter whose
// frequency falls; dust is the same family, much quieter, with noise mixed into
// each click and high-passed; a scratch is a defect on the record that the
// needle hits once per revolution, for a few to tens of revolutions, at a
// slightly different moment and depth each time, and mostly centred in the
// stereo image.
//go:generate sh -c "go test -run TestGenerateTables -write . && go test -tags gen24k -run TestGenerateTables -write ."

package noise

// LinkRate is the I2S sample rate the pedal runs at, and the rate the banks
// that are stored at "48 kHz" are stored at.
const LinkRate = 48000

// GenRate is the rate the noise generators run at: LinkRate, or half of it
// with -tags gen24k. Construct the effects with this sample rate; at the half
// rate they compute every other link frame and the pedal interpolates linearly
// up to the link rate. Events, scratch periods and pop sweeps are in real time
// at both.
const GenRate = LinkRate >> genShift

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
