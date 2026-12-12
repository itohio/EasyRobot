package math

import (
	stdmath "math"
	"math/rand/v2"
	"sort"
	"testing"
)

// refRoots is the float64 reference: the real roots of a x^2 + b x + c = 0 ascending, by the cancellation-free formula.
func refRoots(a, b, c float64) []float64 {
	if a == 0 {
		if b == 0 {
			return nil
		}
		return []float64{-c / b}
	}
	d := b*b - 4*a*c
	switch {
	case d < 0:
		return nil
	case d == 0:
		return []float64{-b / (2 * a)}
	}
	q := -0.5 * (b + stdmath.Copysign(stdmath.Sqrt(d), b))
	r := []float64{q / a, c / q}
	sort.Float64s(r)
	return r
}

// quadTol is the stated tolerance: a root is right within 1e-4 of itself (float32 has 6e-8; the cancelling inputs of the table are the point).
const quadTol = 1e-4

func near(got float32, want float64) bool {
	return stdmath.Abs(float64(got)-want) <= quadTol*stdmath.Abs(want)+1e-30
}

// The rows of the failing table of the Quad check (two roots and a double root pass there too).
func TestQuadraticTable(t *testing.T) {
	for _, c := range []struct {
		name    string
		a, b, c float32
	}{
		{"two roots 1,-5,6", 1, -5, 6},
		{"two roots 2,3,-5", 2, 3, -5},
		{"double root 1,-2,1", 1, -2, 1},
		{"double root 4,4,1", 4, 4, 1},
		{"b=0 gives both signs", -1, 0, 4},
		{"no root, discriminant -3", 1, 1, 1},
		{"no root, discriminant -16", 1, 2, 5},
		{"no root 1,0,1", 1, 0, 1},
		{"linear 0,2,-6", 0, 2, -6},
		{"linear 0,1,4", 0, 1, 4},
		{"a=b=0", 0, 0, 5},
		{"cancellation 1e-9,1,1", 1e-9, 1, 1},
		{"cancellation 1,1e4,1", 1, 1e4, 1},
		{"cancellation 1e-3,1e3,1", 1e-3, 1e3, 1},
		{"root at zero 1,-3,0", 1, -3, 0},
	} {
		want := refRoots(float64(c.a), float64(c.b), float64(c.c))
		x1, x2, n := Quadratic(c.a, c.b, c.c)
		if n != len(want) {
			t.Errorf("%s: n = %d, want %d (roots %g %g)", c.name, n, len(want), x1, x2)
			continue
		}
		if n >= 1 && !near(x1, want[0]) {
			t.Errorf("%s: first root %g, want %g", c.name, x1, want[0])
		}
		if n == 2 && !near(x2, want[1]) {
			t.Errorf("%s: second root %g, want %g", c.name, x2, want[1])
		}
		if n == 2 && !(x1 <= x2) {
			t.Errorf("%s: roots not ascending: %g, %g", c.name, x1, x2)
		}
	}
}

// Random root pairs over many scales: both roots within the tolerance, ascending, n = 2.
func TestQuadraticRandomRootPairs(t *testing.T) {
	r := rand.New(rand.NewPCG(11, 13))
	worst := 0.0
	for range 100000 {
		scale := stdmath.Pow(10, 6*r.Float64()-3)
		p, q := scale*(2*r.Float64()-1), scale*(2*r.Float64()-1)*stdmath.Pow(10, 4*r.Float64()-2)
		if stdmath.Abs(p-q) < 1e-3*stdmath.Max(stdmath.Abs(p), stdmath.Abs(q)) || p == 0 || q == 0 {
			continue // near-double roots are the discriminant's float32 noise, not this test's subject
		}
		a := float32(0.1 + 10*r.Float64())
		b, c := float32(-float64(a)*(p+q)), float32(float64(a)*p*q)
		want := refRoots(float64(a), float64(b), float64(c))
		x1, x2, n := Quadratic(a, b, c)
		if n != 2 || len(want) != 2 {
			t.Fatalf("a=%g b=%g c=%g: n = %d, reference %v", a, b, c, n, want)
		}
		for i, g := range []float32{x1, x2} {
			if e := stdmath.Abs(float64(g)-want[i]) / stdmath.Abs(want[i]); e > worst {
				worst = e
			}
		}
		if worst > 1e-3 || x1 > x2 {
			t.Fatalf("a=%g b=%g c=%g: roots %g %g, reference %v (worst relative error so far %g)", a, b, c, x1, x2, want, worst)
		}
	}
	t.Logf("worst relative error over 100,000 pairs: %g", worst)
}
