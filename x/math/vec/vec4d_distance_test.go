package vec

import (
	"math"
	"testing"
)

func TestVector4DDistanceMatchesDefinition(t *testing.T) {
	cases := []struct{ a, b Vector4D }{
		{Vector4D{0, 0, 0, 0}, Vector4D{0, 0, 0, 0}},
		{Vector4D{1, 2, 3, 4}, Vector4D{1, 2, 3, 4}},
		{Vector4D{1, 2, 3, 4}, Vector4D{0, 0, 0, 0}},
		{Vector4D{0, 0, 0, 0}, Vector4D{1, 2, 3, 4}},
		{Vector4D{-1, 5, 0.5, 2}, Vector4D{3, -2, 0.25, 8}},
		{Vector4D{0, 0, 0, 1}, Vector4D{0, 0, 0, 3}}, // only w differs
	}
	for _, c := range cases {
		var want float64
		for i := range c.a {
			d := float64(c.a[i]) - float64(c.b[i])
			want += d * d
		}
		a, b := c.a, c.b
		if got := a.DistanceSqr(b); math.Abs(float64(got)-want) > 1e-4 {
			t.Errorf("%v.DistanceSqr(%v) = %v, want %v", c.a, c.b, got, want)
		}
		if got := a.Distance(b); math.Abs(float64(got)-math.Sqrt(want)) > 1e-4 {
			t.Errorf("%v.Distance(%v) = %v, want %v", c.a, c.b, got, math.Sqrt(want))
		}
		if a != c.a || b != c.b {
			t.Errorf("operands modified: %v %v", a, b)
		}
	}
}

func TestVector4DDistanceDoesNotAllocate(t *testing.T) {
	a, b := Vector4D{1, 2, 3, 4}, Vector4D{4, 3, 2, 1}
	var sink float32
	if n := testing.AllocsPerRun(100, func() { sink += a.Distance(b) + a.DistanceSqr(b) }); n != 0 {
		t.Errorf("Distance+DistanceSqr allocate %v times per run, want 0", n)
	}
	_ = sink
}
