package math

import (
	"github.com/chewxy/math32"
)

const magic32 = 0x5F375A86

// SQR returns a*a.
func SQR(a float32) float32 {
	return a * a
}

// Number is the constraint for the built-in signed and unsigned integer types (including uintptr), float32 and float64, and types derived from them.
type Number interface {
	~int | ~int8 | ~int16 | ~int32 | ~int64 |
		~uint | ~uint8 | ~uint16 | ~uint32 | ~uint64 | ~uintptr |
		~float32 | ~float64
}

// Pytag returns (a^2+b^2)^(1/2) without overflow.
func Pytag(a, b float32) float32 {
	absa := math32.Abs(a)
	absb := math32.Abs(b)
	if absa > absb {
		return absa * math32.Sqrt(1.0+SQR(absb/absa))
	} else {
		if absb > 0 {
			return absb * math32.Sqrt(1.0+SQR(absa/absb))
		}
		return 0
	}
}

// Quadratic returns the real roots of a x^2 + b x + c = 0 in ascending order and how many distinct there are (0, 1 or 2).
// a == 0 is the linear equation; no root is reported as n == 0, never as (0, 0). Cancellation-free (the larger-magnitude
// root from the sign-matched sum, the other from c/q).
func Quadratic(a, b, c float32) (x1, x2 float32, n int) {
	if a == 0 {
		if b == 0 {
			return 0, 0, 0
		}
		return -c / b, 0, 1
	}
	d := b*b - 4*a*c
	switch {
	case d < 0:
		return 0, 0, 0
	case d == 0:
		return -b / (2 * a), 0, 1
	}
	q := -0.5 * (b + math32.Copysign(math32.Sqrt(d), b))
	x1, x2 = q/a, c/q
	if x1 > x2 {
		x1, x2 = x2, x1
	}
	return x1, x2, 2
}

// FastISqrt approximates 1/sqrt(x) with the fast inverse square root bit trick and one
// Newton iteration; see
// https://medium.com/@adrien.za/fast-inverse-square-root-in-go-and-javascript-for-fun-6b891e74e5a8
func FastISqrt(x float32) float32 {
	// If n is negative return NaN
	// if x < 0 {
	// 	return float32(math.NaN())
	// }

	// n2 and th are for one iteration of Newton's method later
	n2, th := x*0.5, float32(1.5)
	// Use math.Float32bits to represent the float32, n, as
	// an uint32 without modification.
	b := math32.Float32bits(x)
	// Use the new uint32 view of the float32 to shift the bits
	// of the float32 1 to the right, chopping off 1 bit from
	// the fraction part of the float32.
	b = magic32 - (b >> 1)
	// Use math.Float32frombits to convert the uint32 bits back
	// into their float32 representation, again no actual change
	// in the bits, just a change in how we treat them in memory.
	// f is now our answer of 1 / sqrt(n)
	f := math32.Float32frombits(b)
	// Perform one iteration of Newton's method on f to improve
	// accuracy
	f *= th - (n2 * f * f)

	// And return our fast inverse square root result
	return f
}

// Min returns the smaller of a and b; if they compare equal (or a NaN is involved) it returns b.
func Min[T Number](a, b T) T {
	if a < b {
		return a
	}
	return b
}

// Max returns the larger of a and b; if they compare equal (or a NaN is involved) it returns b.
func Max[T Number](a, b T) T {
	if a > b {
		return a
	}
	return b
}

// Clamp returns a limited to [min, max]; the upper bound is checked first, so min > max returns max for a above max and min otherwise. A NaN a is returned unchanged.
func Clamp[T Number](a, min, max T) T {
	switch {
	case a > max:
		return max
	case a < min:
		return min
	default:
		return a
	}
}
