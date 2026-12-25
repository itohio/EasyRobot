package iir

import (
	"math"
	_ "unsafe" // TinyGo honours //go:section only in a package that imports unsafe
)

// SVF is a 2nd-order low-pass for 24-bit samples that costs about a third of Q30 on an RP2040: a TPT (zero-delay feedback) state-variable
// section, in 32-bit integer arithmetic with no 64-bit multiply and no function call, so that it runs from RAM on a core that must not
// touch the flash. Q30 spends five calls of about 42 cycles each on 64-bit products; the SVF spends six inline 32-bit multiplies.
//
// The structure is Zavalishin's: with g = tan(pi fc / fs), k = 1/Q, a1 = 1/(1+g(g+k)) and a2 = g a1, and the two integrator states s1 and s2
// (s2 is the low-pass output's integrator),
//
//	v3 = x - s2;  v1 = a1 s1 + a2 v3;  v2 = s2 + g v1;  s1 = 2 v1 - s1;  s2 = 2 v2 - s2;  y = v2
//
// (the textbook form has v2 = s2 + a2 s1 + a3 v3 with a3 = g a2: the same, with g v1 collected, and one product fewer).
//
// Why this one: its DC gain is exactly 1 whatever the coefficients are rounded to (at DC s1 = 0, so v1 = 0 and v3 = 0), and it stays well
// conditioned at a cutoff far below fs, where a biquad's poles crowd around 1 and need 30-bit coefficients. a1, a2 and g/8 are positive and at
// most 1 (g reaches 4.5 at 0.42 fs, hence the 8), and each is kept as a 15-bit mantissa and a shift, because g/8 is 8e-4 at 100 Hz and a fixed
// point of 15 fraction bits would leave it ten bits.
//
// A product is state x m >> (15+e) with the state split at bit 15 (hi 17 bits signed, lo 15 bits unsigned), so that each part times m fits
// 32 bits. What the shift drops is not lost: every product carries what it dropped into the next sample (error feedback), the way Q30's rem
// does, because without it the rounding leaves a dead band of 1/a2 state steps (154 at 100 Hz) in which the output stops short of where it
// should be and a low cutoff sticks in a limit cycle. a1 s1 (e = 0) carries the 15 bits under its last bit; a2 v3 and (g/8) v1 carry the part
// of the sum that the shift by e dropped; the 15 bits under the split of those two are not carried, a bias of half a unit of the sum that
// moves the rest point by at most a few state steps, under a quarter of a least significant bit of the sample.
//
// The state has svfFrac extra fraction bits under the 24-bit sample. That leaves three bits of headroom for a section at its resonance: a
// Q above 1.2 (DesignSVF clamps it) can take the state past 32 bits at the top of the cutoff range with full-scale input, and 32-bit state wraps.
type SVF struct {
	c      SVFCoeffs
	s1, s2 int32
	r1     uint32 // the remainder of a1 s1: the 15 bits under its last bit
	r2, r3 int32  // the remainders of a2 v3 and (g/8) v1: what the shift by e dropped, 0 to 2^e
}

// SVFCoeffs is a designed SVF section: four 32-bit words, so that a design made on one core can be copied as words to the core that runs it
// (as Q30Coeffs is). M1, M2 and M3 are the 15-bit mantissas of a1, a2 and g/8, and E is the exponent of a2 and g/8, less 15.
type SVFCoeffs struct {
	M1, M2, M3 int32
	E          uint32
}

// ButterworthQ is the quality factor of a 2nd-order Butterworth low-pass, the pedal's: what DesignSVF takes for the response of
// NewButterworthLowPass(2, ...).
const ButterworthQ = math.Sqrt2 / 2

const (
	svfFrac    = 5 // extra fraction bits of the state under the 24-bit sample
	svfMaxExp  = 30
	svfMaxQ    = 1.2
	svfMaxFrac = 0.42 // the highest cutoff, as a fraction of fs (20.2 kHz at 48 kHz)
)

// DesignSVF designs the section for cutoff fc Hz (1 Hz up to 0.42 fs), quality factor q (0.5 to 1.2; ButterworthQ is Butterworth) and sample
// rate fs Hz. It uses float (and math.Tan) and allocates nothing: it is for the core that may use float, and SVF.Set puts the result in a section
// on the core that may not.
//
// a1 is at most 1 and is kept as m1/2^15 with m1 below 2^15 (15 bits at 100 Hz, 9 at 20 kHz where a1 is 0.02).
// a2 and g/8 share one exponent, the largest at which both mantissas stay below 2^15 (at most 15 more than the split's 15, so that
// the remainder fits 32 bits): the larger has 15 bits and the smaller at least 12.
//
// The three mantissas are not simply rounded. The response is a function of a1, a2 and g together, and each rounded alone leaves an error
// of half a mantissa step that adds to the others': at 100 Hz a1 is 0.991 and its step of 3e-5 is 0.3 % of the 1-a1 that sets the pole. The
// response error is, for the sizes involved, linear in the three coefficient errors: sum over a log-spaced grid of frequencies of
// |dH/da1 da1 + dH/da2 da2 + dH/dg dg|^2 (weighted by w d(ln w): white noise's share of each band), a quadratic form in (da1, da2, dg). The
// mantissas are the point of the lattice within 3 steps of the rounded one (343 points) at which that form is least; the rounded one is
// among them, so it is never worse than rounding. It costs no more than a few thousand float operations and nothing at run time.
func DesignSVF(fc, q, fs float64) SVFCoeffs {
	fc = math.Min(math.Max(fc, 1), svfMaxFrac*fs)
	q = math.Min(math.Max(q, 0.5), svfMaxQ)
	g := math.Tan(math.Pi * fc / fs)
	k := 1 / q
	a1 := 1 / (1 + g*(g+k))
	a2, g8 := g*a1, g/8
	e := uint32(15)
	for e < svfMaxExp && math.Max(a2, g8)*float64(uint32(1)<<(e+1)) < 1<<15 {
		e++
	}
	c := SVFCoeffs{M1: svfMantissa(a1, 15), M2: svfMantissa(a2, e), M3: svfMantissa(g8, e), E: e - 15}
	gram := svfErrorForm(a1, a2, g, fc, fs)
	return svfBestNearby(c, gram, a1, a2, g, e)
}

// svfMantissa is c as a mantissa under the exponent e: c*2^e rounded, kept in 1 to 2^15-1.
func svfMantissa(c float64, e uint32) int32 {
	return int32(math.Min(math.Max(math.Round(c*float64(uint32(1)<<e)), 1), 1<<15-1))
}

// svfErrorForm is the quadratic form of the response error in the errors of (a1, a2, g): G[i][j] = sum w Re(conj(J_i)
// J_j), J the three partial derivatives of H = a2 g u / D, u = (z+1)/(z-1), D = 1 - a1 p + a2 g r, p = 2/(z+1),
// r = 2/(z-1), over a log-spaced grid of 48 frequencies from fc/8 up to fs/2.
func svfErrorForm(a1, a2, g, fc, fs float64) (gram [3][3]float64) {
	w0 := math.Pi * fc / fs / 8 // from fc/8 up to fs/2 (omega = pi): below it H is 1 and the errors vanish
	const points = 48
	ratio := math.Pow(math.Pi/w0, 1/float64(points-1))
	w := w0
	for range points {
		z := complex(math.Cos(w), math.Sin(w))
		u := (z + 1) / (z - 1)
		p := 2 / (z + 1)
		r := 2 / (z - 1)
		d := 1 - complex(a1, 0)*p + complex(a2*g, 0)*r
		d2 := d * d
		t := (1 - complex(a1, 0)*p) / d2 * u
		j := [3]complex128{complex(a2*g, 0) * u * p / d2, complex(g, 0) * t, complex(a2, 0) * t}
		wt := w * (ratio - 1) / ratio // w d(ln w)
		for x := range 3 {
			for y := range 3 {
				gram[x][y] += wt * (real(j[x])*real(j[y]) + imag(j[x])*imag(j[y]))
			}
		}
		w *= ratio
	}
	return gram
}

// svfBestNearby returns the point of the lattice within 3 steps of the rounded mantissas c (exponent e) at which the
// error form gram, for the exact coefficients a1, a2 and g, is least; c itself is one of the 343 points.
func svfBestNearby(c SVFCoeffs, gram [3][3]float64, a1, a2, g float64, e uint32) SVFCoeffs {
	sc := float64(uint32(1) << e)
	best := math.Inf(1)
	out := c
	for d1 := -3; d1 <= 3; d1++ {
		n1 := int(c.M1) + d1
		if n1 < 1 || n1 > 1<<15-1 {
			continue
		}
		for d2 := -3; d2 <= 3; d2++ {
			n2 := int(c.M2) + d2
			if n2 < 1 || n2 > 1<<15-1 {
				continue
			}
			for d3 := -3; d3 <= 3; d3++ {
				n3 := int(c.M3) + d3
				if n3 < 1 || n3 > 1<<15-1 {
					continue
				}
				x := [3]float64{float64(n1)/(1<<15) - a1, float64(n2)/sc - a2, 8*float64(n3)/sc - g}
				var cost float64
				for i := range 3 {
					for l := range 3 {
						cost += x[i] * gram[i][l] * x[l]
					}
				}
				if cost < best {
					best, out.M1, out.M2, out.M3 = cost, int32(n1), int32(n2), int32(n3)
				}
			}
		}
	}
	return out
}

// Set changes the coefficients, keeping the state: a change between samples is a small transient, not a restart (as Q30.Set). It is a copy of
// four words, RAM-resident, with no float and no call, so the audio core can run it on every change of cutoff.
//
//go:section .ramfuncs
//go:noinline
func (f *SVF) Set(c SVFCoeffs) { f.c = c }

// Reset clears the state.
func (f *SVF) Reset() { f.s1, f.s2, f.r1, f.r2, f.r3 = 0, 0, 0, 0, 0 }

// Follow sets the state to a steady input x, so that a section run after being bypassed starts from the signal, not from silence.
//
//go:section .ramfuncs
//go:noinline
func (f *SVF) Follow(x int32) {
	f.s1, f.s2 = 0, x<<svfFrac
	f.r1, f.r2, f.r3 = 0, 0, 0
}

// Process filters one 24-bit sample (within +-2^23) and returns the output, rounded and saturated to 24 bits.
//
// A product of the state v (split vh = v>>15 signed, vl = v&0x7FFF) and a coefficient m/2^(15+e) is
//
//	b = vl*m + r;  t = vh*m + b>>15;  q = t>>e;  r = (t - q<<e)<<15 | b&0x7FFF
//
// q is the product, rounded down, and r the part of it that was rounded away, which the next sample adds back. Written out three times by
// hand, with the shift counts masked so that the compiler adds no range test: no call is left in it, and the only branch taken on a sample
// in range is none (the disassembly is in the report).
//
//go:section .ramfuncs
//go:noinline
func (f *SVF) Process(x int32) int32 {
	s1, s2 := f.s1, f.s2
	v3 := x<<svfFrac - s2
	e := f.c.E & 31

	// a1 s1: the exponent is 15, the split's own, so the product is the sum of the two parts and what is under it is the remainder
	hs := s1 >> 15
	b := uint32(s1-hs<<15)*uint32(f.c.M1) + f.r1
	bh := b >> 15
	f.r1 = b - bh<<15
	q := hs*f.c.M1 + int32(bh)
	// a2 v3
	hv := v3 >> 15
	t := hv*f.c.M2 + int32(uint32(v3-hv<<15)*uint32(f.c.M2)>>15) + f.r2
	p := t >> e
	f.r2 = t - p<<e
	v1 := q + p

	// g v1: (g/8) v1, taken eight times when it is added
	hs = v1 >> 15
	t = hs*f.c.M3 + int32(uint32(v1-hs<<15)*uint32(f.c.M3)>>15) + f.r3
	q = t >> e
	f.r3 = t - q<<e

	f.s1 = 2*v1 - s1
	f.s2 = s2 + q<<4
	y := (s2 + q<<3 + 1<<(svfFrac-1)) >> svfFrac
	if y != y<<8>>8 { // not a 24-bit value (no literal, no taken branch in range): the sign says which end
		y = q30Max ^ y>>31
	}
	return y
}
