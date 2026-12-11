package iir

import (
	"math"
	_ "unsafe" // TinyGo honours //go:section only in a package that imports unsafe
)

// This file is the integer path of the 2nd-order sections the float designs above return. A float32 IIR costs about 2700 cycles a sample
// on an RP2040 (no FPU: soft-float library calls), more than two 48 kHz channels leave a 200 MHz core; the same section in 32-bit integer
// arithmetic, in RAM, costs a fraction of that. The design stays the float one: DesignQ30 turns its coefficients (b and a from GetCoeffs,
// built once on a core that may use float and allocate) into Q30 integers, and Q30 only runs them.

const (
	q30Bits   = 30
	q30Frac   = 6 // extra fraction bits of the state: the output's rounding does not feed back into the recursion
	q30Max    = 1<<23 - 1
	q30Min    = -1 << 23
	q30StateM = q30Max << q30Frac
	q30State0 = q30Min << q30Frac
)

// Q30Coeffs is a 2nd-order section with coefficients in Q30 (value * 2^30, each within [-2, 2)) and a0 = 1:
//
//	y[n] = B0 x[n] + B1 x[n-1] + B2 x[n-2] - A1 y[n-1] - A2 y[n-2]
type Q30Coeffs struct{ B0, B1, B2, A1, A2 int32 }

// DesignQ30 converts b = [b0 b1 b2] and a = [1 a1 a2] (as GetCoeffs of a 2nd-order design returns them) to Q30. A1 and A2 are rounded
// first and B1 is then set so that B0+B1+B2 = 1+A1+A2 exactly: the DC gain is 1 in the integers whatever the rounding of the others
// (it is meant for low-pass sections, whose DC gain is 1). It panics unless b and a hold three coefficients.
func DesignQ30(b, a []float32) Q30Coeffs {
	if len(b) != 3 || len(a) != 3 {
		panic("DesignQ30: a 2nd-order section has three b and three a coefficients")
	}
	const one = 1 << q30Bits
	q := func(v float32) int32 { return int32(math.Round(float64(v) * one)) }
	c := Q30Coeffs{B0: q(b[0]), B2: q(b[2]), A1: q(a[1]), A2: q(a[2])}
	c.B1 = one + c.A1 + c.A2 - c.B0 - c.B2
	return c
}

// Gain returns the magnitude of the section's response at f Hz (sample rate fs), from its integer coefficients.
func (c Q30Coeffs) Gain(f, fs float64) float64 {
	const one = 1 << q30Bits
	w := 2 * math.Pi * f / fs
	c1, s1, c2, s2 := math.Cos(w), -math.Sin(w), math.Cos(2*w), -math.Sin(2*w)
	nr := float64(c.B0)/one + float64(c.B1)/one*c1 + float64(c.B2)/one*c2
	ni := float64(c.B1)/one*s1 + float64(c.B2)/one*s2
	dr := 1 + float64(c.A1)/one*c1 + float64(c.A2)/one*c2
	di := float64(c.A1)/one*s1 + float64(c.A2)/one*s2
	return math.Hypot(nr, ni) / math.Hypot(dr, di)
}

// Q30 runs a Q30Coeffs section on 24-bit samples (two's complement, within +-2^23) with direct form I, a 64-bit accumulator made of
// 32-bit multiplies (the Cortex-M0+ has no 64-bit multiply, and the compiler's helper is in flash) and the state kept with 6 extra fraction
// bits. It allocates nothing and uses no float; Process is RAM-resident on the RP2040 (see scripts/check-ramfuncs.sh in the pedal repo for
// the way to check it).
type Q30 struct {
	c              Q30Coeffs
	x1, x2, y1, y2 int32
	rem            int32 // the part of the last sum below the state's last bit, added to the next: without it a low cutoff sticks in a limit cycle
}

// Set changes the coefficients, keeping the state: a change between samples is a small transient, not a restart.
func (q *Q30) Set(c Q30Coeffs) { q.c = c }

// Reset clears the state.
func (q *Q30) Reset() { q.x1, q.x2, q.y1, q.y2, q.rem = 0, 0, 0, 0, 0 }

// Follow sets the state to a steady input x, so that a section run after being bypassed starts from the signal, not from silence.
//
//go:section .ramfuncs
//go:noinline
func (q *Q30) Follow(x int32) {
	v := x << q30Frac
	q.x1, q.x2, q.y1, q.y2, q.rem = v, v, v, v, 0
}

// mul32 returns a*b in 64 bits from 32-bit multiplies: a = ah*2^16 + al and b = bh*2^16 + bl with ah, bh signed 16 bits and al, bl
// unsigned; every partial product fits 32 bits.
//
//go:section .ramfuncs
//go:noinline
func mul32(a, b int32) int64 {
	ah, al := a>>16, uint32(a)&0xFFFF
	bh, bl := b>>16, uint32(b)&0xFFFF
	hh := ah * bh
	m1 := ah * int32(bl)
	m2 := int32(al) * bh
	ll := al * bl
	return int64(hh)<<32 + (int64(m1)+int64(m2))<<16 + int64(ll)
}

// Process filters one sample and returns the output, rounded and saturated to 24 bits.
//
//go:section .ramfuncs
//go:noinline
func (q *Q30) Process(x int32) int32 {
	c := &q.c
	x0 := x << q30Frac
	acc := mul32(c.B0, x0) + mul32(c.B1, q.x1) + mul32(c.B2, q.x2) - mul32(c.A1, q.y1) - mul32(c.A2, q.y2) + int64(q.rem)
	y64 := acc >> q30Bits // back to the state's scale, rounded down; the remainder goes to the next sample (error feedback)
	q.rem = int32(acc - y64<<q30Bits)
	y := int32(y64)
	if y64 > q30StateM {
		y, q.rem = q30StateM, 0
	} else if y64 < q30State0 {
		y, q.rem = q30State0, 0
	}
	q.x2, q.x1 = q.x1, x0
	q.y2, q.y1 = q.y1, y
	return (y + 1<<(q30Frac-1)) >> q30Frac
}
