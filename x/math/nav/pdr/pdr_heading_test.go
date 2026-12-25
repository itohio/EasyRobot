package pdr

import (
	"math"
	"testing"
)

// Heading rotates the axis by q, and a rotation by q is the same whatever q's length: q v q⁻¹. The formula it uses
// (v + w·t + u × t) is that rotation only for a unit q; a quaternion scaled by s turned the axis by v + s²(Rv − v) and
// pointed it elsewhere: a 90° yaw read 126.9° at scale 2 and 18.4° at scale 0.5.
func TestHeadingIsTheSameForAScaledQuaternion(t *testing.T) {
	defer deadline(t)()
	// 90° yaw, 30° pitch about y: a general attitude
	cy, sy := math.Cos(math.Pi/4), math.Sin(math.Pi/4)
	cp, sp := math.Cos(math.Pi/12), math.Sin(math.Pi/12)
	q := [4]float64{cy * cp, -sy * sp, cy * sp, sy * cp}
	axis := [3]float32{1, 0.2, -0.1}
	unit := [4]float32{float32(q[0]), float32(q[1]), float32(q[2]), float32(q[3])}
	want, ok := Heading(unit, axis)
	if !ok {
		t.Fatal("setup: the unit quaternion has no heading")
	}
	for _, s := range []float32{0.001, 0.5, 2, 1000} {
		scaled := [4]float32{s * unit[0], s * unit[1], s * unit[2], s * unit[3]}
		got, ok := Heading(scaled, axis)
		if !ok || math.Abs(math.Remainder(float64(got-want), 2*math.Pi)) > 1e-5 {
			t.Errorf("quaternion scaled by %g: heading %v ok %v, the unit quaternion's is %v", s, got, ok, want)
		}
	}
}

// A zero, NaN or infinite quaternion or axis points nowhere: ok is false, not a NaN heading reported as good.
func TestHeadingRefusesWhatHasNoDirection(t *testing.T) {
	defer deadline(t)()
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	cases := map[string]struct {
		q    [4]float32
		axis [3]float32
	}{
		"zero quaternion": {[4]float32{}, [3]float32{1, 0, 0}},
		"NaN quaternion":  {[4]float32{nan, 0, 0, 0}, [3]float32{1, 0, 0}},
		"Inf quaternion":  {[4]float32{1, inf, 0, 0}, [3]float32{1, 0, 0}},
		"NaN axis":        {[4]float32{1, 0, 0, 0}, [3]float32{nan, 0, 0}},
		"Inf axis":        {[4]float32{1, 0, 0, 0}, [3]float32{inf, 0, 0}},
	}
	for name, c := range cases {
		if h, ok := Heading(c.q, c.axis); ok {
			t.Errorf("%s: heading %v reported ok", name, h)
		}
	}
}
