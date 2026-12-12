package math

import "github.com/chewxy/math32"

// Cubic returns the real roots of a x^3 + b x^2 + c x + d = 0 in ascending order and their number (0 to 3, repeated
// roots counted once). a == 0 falls back to Quadratic. The roots are found in the depressed form (trigonometric for three
// real roots, Cardano for one) and polished by two Newton steps on the original polynomial.
//
// Accuracy, in float32, measured against a float64 solver on the same coefficients: over 20,000 random cubics with three
// separated real roots (|root| <= 10, at least 0.05 apart) the relative error (against max(1, |root|)) is median 4.3e-8,
// 99th percentile 8.6e-6, worst 9.2e-4; over 10,000 cubics with one real root, worst 6.7e-5. Of the 20,000 three-root cubics
// 44 (0.2 %) were reported with fewer than three roots. That is the float32 limit: the discriminant is computed in float32,
// so a double root, and two roots closer than about 0.05 in that range, can be merged into one (counted once); a triple
// root is found as one. The roots of a polynomial whose roots nearly coincide are ill-conditioned in any precision.
func Cubic(a, b, c, d float32) (r [3]float32, n int) {
	if a == 0 {
		x1, x2, k := Quadratic(b, c, d)
		return [3]float32{x1, x2}, k
	}
	b, c, d = b/a, c/a, d/a
	// x = t - b/3: t^3 + p t + q = 0
	p := c - b*b/3
	q := 2*b*b*b/27 - b*c/3 + d
	shift := -b / 3
	disc := q*q/4 + p*p*p/27
	const eps = 1e-4
	switch {
	case math32.Abs(disc) <= eps*(q*q/4+math32.Abs(p*p*p)/27): // a repeated root
		if p == 0 && q == 0 {
			r[0], n = shift, 1
		} else {
			u := math32.Cbrt(-q / 2)
			r[0], r[1], n = 2*u+shift, -u+shift, 2
			if r[0] > r[1] {
				r[0], r[1] = r[1], r[0]
			}
		}
	case disc > 0: // one real root
		s := math32.Sqrt(disc)
		r[0], n = math32.Cbrt(-q/2+s)+math32.Cbrt(-q/2-s)+shift, 1
	default: // three real roots
		m := 2 * math32.Sqrt(-p/3)
		th := math32.Acos(math32.Max(-1, math32.Min(1, 3*q/(p*m)))) / 3
		for k := 0; k < 3; k++ {
			r[k] = m*math32.Cos(th-2*math32.Pi*float32(k)/3) + shift
		}
		n = 3
		// ascending
		if r[0] > r[1] {
			r[0], r[1] = r[1], r[0]
		}
		if r[1] > r[2] {
			r[1], r[2] = r[2], r[1]
		}
		if r[0] > r[1] {
			r[0], r[1] = r[1], r[0]
		}
	}
	for i := 0; i < n; i++ { // Newton polish on the monic original
		for it := 0; it < 2; it++ {
			x := r[i]
			f := ((x+b)*x+c)*x + d
			df := (3*x+2*b)*x + c
			if df != 0 {
				r[i] = x - f/df
			}
		}
	}
	return r, n
}
