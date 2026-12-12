package walk

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/ease"
	"math"
	"math/rand/v2"
	"testing"
)

// minJerkRef is the minimum-jerk function this package had before it called ease.MinimumJerk, as it was.
func minJerkRef(t float32) float32 {
	t = math32.Max(0, math32.Min(1, t))
	return t * t * t * (10 + t*(-15+6*t))
}

// ease.MinimumJerk must be bit for bit what the package's own copy was, on and around [0,1] and for the values outside, so that the gait's
// output does not change by a bit. This package has no exception, -0 included: its old copy returned +0 as ease.MinimumJerk does.
func TestMinimumJerkIsEaseMinimumJerkBitForBit(t *testing.T) {
	negZero := float32(math.Copysign(0, -1))
	n := 0
	check := func(x float32) {
		t.Helper()
		n++
		want, got := minJerkRef(x), ease.MinimumJerk(x)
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
	check(negZero) // -0: old +0 and ease +0, as the bits show
	// random values within [-0.001, 1.001]
	r := rand.New(rand.NewPCG(7, 9))
	for range 1000000 {
		check(-0.001 + 1.002*r.Float32())
	}
	// outside the range, and not finite
	for _, x := range []float32{-1, -100, 2, 100, float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())} {
		check(x)
	}
	t.Logf("%d samples, all bit-identical", n)
}
