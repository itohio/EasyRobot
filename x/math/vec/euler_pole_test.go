package vec

import (
	"math"
	"math/rand"
	"testing"
)

type quatXYZW64 [4]float64 // x, y, z, w

func hamiltonProduct64(a, b quatXYZW64) quatXYZW64 {
	return quatXYZW64{
		a[3]*b[0] + a[0]*b[3] + a[1]*b[2] - a[2]*b[1],
		a[3]*b[1] - a[0]*b[2] + a[1]*b[3] + a[2]*b[0],
		a[3]*b[2] + a[0]*b[1] - a[1]*b[0] + a[2]*b[3],
		a[3]*b[3] - a[0]*b[0] - a[1]*b[1] - a[2]*b[2],
	}
}

// quatFromRPY64 is the unit quaternion of R = Rz(yaw)·Ry(pitch)·Rx(roll), the ZYX convention Roll, Pitch and Yaw read.
func quatFromRPY64(roll, pitch, yaw float64) quatXYZW64 {
	qz := quatXYZW64{0, 0, math.Sin(yaw / 2), math.Cos(yaw / 2)}
	qy := quatXYZW64{0, math.Sin(pitch / 2), 0, math.Cos(pitch / 2)}
	qx := quatXYZW64{math.Sin(roll / 2), 0, 0, math.Cos(roll / 2)}
	return hamiltonProduct64(qz, hamiltonProduct64(qy, qx))
}

// Pitch of a unit quaternion at +-90 degrees (and within 1e-6 of it) is +-pi/2, not NaN: in float32 2(wy - xz) of such a
// quaternion can land one rounding step beyond 1, which Asin turns into NaN.
func TestPitchAtThePoleIsFinite(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(4))
	for _, d := range []float64{0, 1e-6} {
		for _, sign := range []float64{1, -1} {
			pitch := sign * (math.Pi/2 - d)
			for range 2000 {
				q := quatFromRPY64(r.Float64()*6-3, pitch, r.Float64()*6-3)
				f := [4]float32{float32(q[0]), float32(q[1]), float32(q[2]), float32(q[3])}
				for name, got := range map[string]float32{
					"Quaternion": Quaternion(f).Pitch(),
					"Vector4D":   Vector4D(f).Pitch(),
					"Vector":     Vector(f[:]).Pitch(),
				} {
					if got != got || math.Abs(float64(got)-pitch) > 1e-3 {
						t.Fatalf("%s.Pitch() of %v (pitch %+.8f) = %v", name, f, pitch, got)
					}
				}
			}
		}
	}
}

// A quaternion that is not a unit one keeps the documented NaN when 2(wy - xz) is outside [-1, 1].
func TestPitchOfANonUnitQuaternionIsNaN(t *testing.T) {
	defer deadline(t)()
	q := Quaternion{0, 1, 0, 1} // 2(wy - xz) = 2
	if got := q.Pitch(); got == got {
		t.Fatalf("Pitch() = %v, want NaN", got)
	}
}
