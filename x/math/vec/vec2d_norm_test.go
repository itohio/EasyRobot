package vec

import (
	"math"
	"testing"
)

// Vector2D.SumSqr is the sum of the squares, as the Accessors interface says (the other Vector types agree), so Magnitude is
// the Euclidean length, Normal a unit vector and NormalFast an approximate one. It returned v[0]*v[1].
func TestVector2DNormIsEuclidean(t *testing.T) {
	defer deadline(t)()
	for _, v := range []Vector2D{{3, 4}, {-3, 4}, {1, 0}, {0, -2}, {0.5, 0.25}, {-7, -1}} {
		x, y := float64(v[0]), float64(v[1])
		sumSqr, mag := x*x+y*y, math.Sqrt(x*x+y*y)
		if d := math.Abs(float64(v.SumSqr()) - sumSqr); d > 1e-5*sumSqr {
			t.Errorf("%v.SumSqr() = %g, want %g", v, v.SumSqr(), sumSqr)
		}
		if d := math.Abs(float64(v.Magnitude()) - mag); d > 1e-5*mag {
			t.Errorf("%v.Magnitude() = %g, want %g", v, v.Magnitude(), mag)
		}
		n := v.Normal().(Vector2D)
		if d := math.Abs(float64(n[0])*mag - x); d > 1e-5*mag {
			t.Errorf("%v.Normal() = %v, want %v/%g", v, n, v, mag)
		}
		if d := math.Abs(float64(n[1])*mag - y); d > 1e-5*mag {
			t.Errorf("%v.Normal() = %v, want %v/%g", v, n, v, mag)
		}
		f := v.NormalFast().(Vector2D)
		if l := math.Hypot(float64(f[0]), float64(f[1])); math.Abs(l-1) > 1e-2 {
			t.Errorf("%v.NormalFast() = %v has length %g, want about 1", v, f, l)
		}
	}
}
