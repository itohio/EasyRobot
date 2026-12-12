package math

import (
	stdmath "math"
	"math/rand/v2"
	"slices"
	"testing"
)

// refCubic is the float64 reference: the real roots of a x^3 + b x^2 + c x + d (the float32 coefficients as given) ascending, repeated
// roots counted once, by the trigonometric and Cardano forms followed by four Newton steps in float64.
func refCubic(a, b, c, d float64) []float64 {
	b, c, d = b/a, c/a, d/a
	p := c - b*b/3
	q := 2*b*b*b/27 - b*c/3 + d
	shift := -b / 3
	disc := q*q/4 + p*p*p/27
	var r []float64
	if disc > 0 {
		s := stdmath.Sqrt(disc)
		r = []float64{stdmath.Cbrt(-q/2+s) + stdmath.Cbrt(-q/2-s) + shift}
	} else {
		m := 2 * stdmath.Sqrt(-p/3)
		th := stdmath.Acos(stdmath.Max(-1, stdmath.Min(1, 3*q/(p*m)))) / 3
		for k := 0; k < 3; k++ {
			r = append(r, m*stdmath.Cos(th-2*stdmath.Pi*float64(k)/3)+shift)
		}
	}
	for i := range r {
		for range 4 {
			x := r[i]
			f := ((x+b)*x+c)*x + d
			df := (3*x+2*b)*x + c
			if df != 0 {
				r[i] = x - f/df
			}
		}
	}
	slices.Sort(r)
	return r
}

// poly32 expands a (x-r1)(x-r2)(x-r3), with the coefficients rounded to float32 as a caller would have them.
func poly32(a float32, r1, r2, r3 float64) (float32, float32, float32, float32) {
	s1 := r1 + r2 + r3
	s2 := r1*r2 + r1*r3 + r2*r3
	s3 := r1 * r2 * r3
	return a, float32(float64(a) * -s1), float32(float64(a) * s2), float32(float64(a) * -s3)
}

func closeTo(got float32, want, tol float64) bool {
	return stdmath.Abs(float64(got)-want) <= tol*stdmath.Max(1, stdmath.Abs(want))
}

func TestCubicThreeSeparatedRoots(t *testing.T) {
	a, b, c, d := poly32(1, 1, 2, 3)
	r, n := Cubic(a, b, c, d)
	if n != 3 || !closeTo(r[0], 1, 1e-5) || !closeTo(r[1], 2, 1e-5) || !closeTo(r[2], 3, 1e-5) {
		t.Fatalf("(x-1)(x-2)(x-3): got %v n=%d", r, n)
	}
	a, b, c, d = poly32(2.5, -4, 0.5, 7) // a leading coefficient other than 1, negative and mixed roots
	r, n = Cubic(a, b, c, d)
	if n != 3 || !closeTo(r[0], -4, 1e-5) || !closeTo(r[1], 0.5, 1e-5) || !closeTo(r[2], 7, 1e-5) {
		t.Fatalf("2.5(x+4)(x-0.5)(x-7): got %v n=%d", r, n)
	}
}

func TestCubicOneRealRoot(t *testing.T) {
	// x^3 + x + 1: one real root, -0.6823278..., and a complex pair
	r, n := Cubic(1, 0, 1, 1)
	if n != 1 || !closeTo(r[0], -0.6823278038280193, 1e-6) {
		t.Fatalf("x^3+x+1: got %v n=%d", r, n)
	}
	// (x-2)(x^2+4x+13): one real root at 2
	r, n = Cubic(1, 2, 5, -26)
	if n != 1 || !closeTo(r[0], 2, 1e-5) {
		t.Fatalf("(x-2)(x^2+4x+13): got %v n=%d", r, n)
	}
}

func TestCubicRepeatedRoots(t *testing.T) {
	// (x-1)^2 (x+2): the double root counts once, so two distinct roots
	a, b, c, d := poly32(1, 1, 1, -2)
	r, n := Cubic(a, b, c, d)
	if n != 2 || !closeTo(r[0], -2, 1e-3) || !closeTo(r[1], 1, 1e-3) {
		t.Fatalf("(x-1)^2(x+2): got %v n=%d", r, n)
	}
	// (x-2)^3: a triple root counts once
	a, b, c, d = poly32(1, 2, 2, 2)
	r, n = Cubic(a, b, c, d)
	if n != 1 || !closeTo(r[0], 2, 1e-3) {
		t.Fatalf("(x-2)^3: got %v n=%d", r, n)
	}
	// x^3: a triple root at 0
	r, n = Cubic(1, 0, 0, 0)
	if n != 1 || r[0] != 0 {
		t.Fatalf("x^3: got %v n=%d", r, n)
	}
}

func TestCubicLeadingZeroFallsBackToQuadratic(t *testing.T) {
	r, n := Cubic(0, 1, -3, 2) // x^2 - 3x + 2
	if n != 2 || !closeTo(r[0], 1, 1e-6) || !closeTo(r[1], 2, 1e-6) {
		t.Fatalf("a=0 quadratic: got %v n=%d", r, n)
	}
	r, n = Cubic(0, 0, 2, -6) // linear: 3
	if n != 1 || !closeTo(r[0], 3, 1e-6) {
		t.Fatalf("a=b=0 linear: got %v n=%d", r, n)
	}
	if _, n = Cubic(0, 1, 0, 1); n != 0 { // x^2 + 1
		t.Fatalf("no root: n=%d", n)
	}
}

// percentile of a sorted slice.
func pct(s []float64, p float64) float64 { return s[int(p*float64(len(s)-1))] }

// Random cubics with three separated real roots (|root| <= 10, pairwise apart by 0.05 or more as the desk measured), against the float64
// reference run on the same float32 coefficients: the relative error of every root.
func TestCubicRandomThreeRootsAgainstReference(t *testing.T) {
	r := rand.New(rand.NewPCG(21, 22))
	var errs []float64
	cubics, merged := 0, 0
	for cubics < 20000 {
		r1, r2, r3 := 20*r.Float64()-10, 20*r.Float64()-10, 20*r.Float64()-10
		rs := []float64{r1, r2, r3}
		slices.Sort(rs)
		if rs[1]-rs[0] < 0.05 || rs[2]-rs[1] < 0.05 {
			continue
		}
		cubics++
		a, b, c, d := poly32(float32(0.5+4*r.Float64()), rs[0], rs[1], rs[2])
		want := refCubic(float64(a), float64(b), float64(c), float64(d))
		got, n := Cubic(a, b, c, d)
		if len(want) != 3 {
			t.Fatalf("reference found %d roots for %g %g %g %g", len(want), a, b, c, d)
		}
		if n != 3 {
			merged++
			continue
		}
		for i := range 3 {
			errs = append(errs, stdmath.Abs(float64(got[i])-want[i])/stdmath.Max(1, stdmath.Abs(want[i])))
		}
	}
	if len(errs) == 0 {
		t.Fatalf("no cubic gave three roots (%d of %d lost a root)", merged, cubics)
	}
	slices.Sort(errs)
	median, p99, worst := pct(errs, 0.5), pct(errs, 0.99), errs[len(errs)-1]
	t.Logf("%d cubics with three separated roots: relative error median %.2g, p99 %.2g, worst %.2g; %d reported fewer than 3 roots", cubics, median, p99, worst, merged)
	if median > 2e-7 || p99 > 5e-5 || worst > 5e-3 {
		t.Errorf("error too large: median %g, p99 %g, worst %g", median, p99, worst)
	}
	if float64(merged) > 0.01*float64(cubics) {
		t.Errorf("%d of %d separated cubics lost a root", merged, cubics)
	}
}

// Random cubics with one real root (a complex pair): the real root is found and n is 1.
func TestCubicRandomOneRoot(t *testing.T) {
	r := rand.New(rand.NewPCG(31, 32))
	worst := 0.0
	for range 10000 {
		x0 := 20*r.Float64() - 10
		re, im := 20*r.Float64()-10, 0.5+5*r.Float64() // x^2 - 2 re x + (re^2 + im^2)
		a := float32(0.5 + 4*r.Float64())
		// (x - x0)(x^2 - 2 re x + re^2 + im^2)
		qb, qc := -2*re, re*re+im*im
		b, c, d := float32(float64(a)*(qb-x0)), float32(float64(a)*(qc-x0*qb)), float32(float64(a)*(-x0*qc))
		want := refCubic(float64(a), float64(b), float64(c), float64(d))
		got, n := Cubic(a, b, c, d)
		if len(want) != 1 || n != 1 {
			t.Fatalf("%g %g %g %g: reference %v, n=%d", a, b, c, d, want, n)
		}
		if e := stdmath.Abs(float64(got[0])-want[0]) / stdmath.Max(1, stdmath.Abs(want[0])); e > worst {
			worst = e
		}
	}
	t.Logf("10000 one-root cubics: worst relative error %.2g", worst)
	if worst > 1e-3 {
		t.Errorf("worst relative error %g", worst)
	}
}
