package support

import (
	"math"
	"math/rand/v2"
	"testing"

	"github.com/itohio/EasyRobot/x/math/ease"
)

// minimumJerkRef is the minimum-jerk function this package had before it called ease.MinimumJerk, as it was.
func minimumJerkRef(t float32) float32 {
	t = clamp01(t)
	return t * t * t * (10 + t*(-15+6*t))
}

// ease.MinimumJerk must be bit for bit what the package's own copy was, on and around [0,1] and for the values outside, so that the gait's
// output does not change by a bit. The one curve-level exception is t = -0: the old support copy returned -0 (clamp01 lets it through) and ease.MinimumJerk returns +0 (math32.Max); they are equal in every arithmetic use.
func TestMinimumJerkIsEaseMinimumJerkBitForBit(t *testing.T) {
	negZero := float32(math.Copysign(0, -1))
	n := 0
	check := func(x float32) {
		t.Helper()
		n++
		want, got := minimumJerkRef(x), ease.MinimumJerk(x)
		if x == 0 && math.Signbit(float64(x)) {
			// the exception: equal as numbers, and the only input where the bits differ
			if got != want || math.Float32bits(got) != 0 {
				t.Fatalf("t=-0: old %g (%#x), ease.MinimumJerk %g (%#x)", want, math.Float32bits(want), got, math.Float32bits(got))
			}
			return
		}
		if math.Float32bits(want) != math.Float32bits(got) && !(want != want && got != got) {
			t.Fatalf("t=%g (%#x): old %g (%#x), ease.MinimumJerk %g (%#x)", x, math.Float32bits(x), want, math.Float32bits(want), got, math.Float32bits(got))
		}
	}
	// the grid from -0.001 to 1.001 in steps of 1e-6, and the exact ends
	for i := int64(-1000); i <= 1001000; i++ {
		check(float32(float64(i) * 1e-6))
	}
	// every neighbour within 4096 ulps of the ends and of the middle, both signs: the values near 0 and 1
	for _, c := range []float32{0, 1, 0.5, -0.001, 1.001} {
		up, down := c, c
		for range 4096 {
			up, down = math.Nextafter32(up, 2), math.Nextafter32(down, -2)
			check(up)
			check(down)
		}
		check(c)
	}
	check(negZero)
	// random values within [-0.001, 1.001]
	r := rand.New(rand.NewPCG(7, 9))
	for range 1000000 {
		check(-0.001 + 1.002*r.Float32())
	}
	// outside the range, and not finite
	for _, x := range []float32{-1, -100, 2, 100, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())} {
		check(x)
	}
	if v := minimumJerkRef(negZero); math.Float32bits(v) != 0x80000000 {
		t.Errorf("the exception is gone: old copy at -0 is %#x", math.Float32bits(v))
	}
	t.Logf("%d samples, bit-identical (t = -0 equal as a number)", n)
}
