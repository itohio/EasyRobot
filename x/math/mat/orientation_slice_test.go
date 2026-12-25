package mat

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// rodrigues is the rotation by angle about the unit axis k: R = cos θ I + sin θ [k]x + (1 - cos θ) k kᵀ (active, right-handed).
func rodrigues(k [3]float64, angle float64) [3][3]float64 {
	c, s := math.Cos(angle), math.Sin(angle)
	return [3][3]float64{
		{c + (1-c)*k[0]*k[0], (1-c)*k[0]*k[1] - s*k[2], (1-c)*k[0]*k[2] + s*k[1]},
		{(1-c)*k[1]*k[0] + s*k[2], c + (1-c)*k[1]*k[1], (1-c)*k[1]*k[2] - s*k[0]},
		{(1-c)*k[2]*k[0] - s*k[1], (1-c)*k[2]*k[1] + s*k[0], c + (1-c)*k[2]*k[2]},
	}
}

// The slice Matrix.Orientation reads its quaternion argument as an axis (elements 0 to 2, unit) and an angle (element 3,
// radians), as its doc says, and writes the rotation matrix of that: the rotation by the angle about the axis.
func TestSliceOrientationIsTheAxisAngleRotation(t *testing.T) {
	defer deadline(t)()
	for _, tc := range []struct {
		axis  [3]float64
		angle float64
	}{
		{[3]float64{1, 0, 0}, 0.9},
		{[3]float64{0, 1, 0}, -1.3},
		{[3]float64{0, 0, 1}, 2.2},
		{[3]float64{0.6, 0, 0.8}, 0.7},
		{[3]float64{-2.0 / 3, 1.0 / 3, 2.0 / 3}, -2.6},
		{[3]float64{0.48, -0.6, 0.64}, 3.0},
	} {
		m := New(3, 3)
		q := vec.Quaternion{float32(tc.axis[0]), float32(tc.axis[1]), float32(tc.axis[2]), float32(tc.angle)}
		got := m.Orientation(q).(Matrix)
		want := rodrigues(tc.axis, tc.angle)
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				if d := math.Abs(float64(got[i][j]) - want[i][j]); d > 1e-6 {
					t.Fatalf("axis %v angle %g: R[%d][%d] = %g, want %g", tc.axis, tc.angle, i, j, got[i][j], want[i][j])
				}
			}
		}
	}
}
