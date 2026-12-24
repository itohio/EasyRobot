package mat

import (
	"testing"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// unitQuat is the rotation by angle about the (not necessarily unit) axis, as x,y,z,w.
func unitQuat(ax, ay, az, angle float32) vec.Quaternion {
	n := math32.Sqrt(ax*ax + ay*ay + az*az)
	s := math32.Sin(angle/2) / n
	return vec.Quaternion{ax * s, ay * s, az * s, math32.Cos(angle / 2)}
}

// rotations covers every branch of the conversion: positive trace, and the
// three trace <= 0 cases (180 degrees about each axis, and a diagonal-dominant one).
func rotations() map[string]vec.Quaternion {
	pi := math32.Pi
	return map[string]vec.Quaternion{
		"identity":       {0, 0, 0, 1},
		"x 180":          unitQuat(1, 0, 0, pi),
		"y 180":          unitQuat(0, 1, 0, pi),
		"z 180":          unitQuat(0, 0, 1, pi),
		"x 90":           unitQuat(1, 0, 0, pi/2),
		"z 30":           unitQuat(0, 0, 1, pi/6),
		"x 170":          unitQuat(1, 0.1, 0.2, 170*pi/180),
		"y 170":          unitQuat(0.1, 1, 0.2, 170*pi/180),
		"z 170":          unitQuat(0.2, 0.1, 1, 170*pi/180),
		"general":        unitQuat(1, 2, 3, 0.7),
		"general 170":    unitQuat(-2, 1, 3, 170*pi/180),
		"general 175 yz": unitQuat(0.2, -1, 2, 175*pi/180),
	}
}

func quatOf(t *testing.T, q vecTypes.Quaternion) vec.Quaternion {
	t.Helper()
	switch v := q.(type) {
	case vec.Quaternion:
		return v
	case *vec.Quaternion:
		return *v
	}
	t.Fatalf("Quaternion() returned %T, want vec.Quaternion", q)
	return vec.Quaternion{}
}

func sameRotation(a, b vec.Quaternion, tol float32) bool {
	var dot float32
	for i := range a {
		dot += a[i] * b[i]
	}
	sign := float32(1)
	if dot < 0 {
		sign = -1
	}
	for i := range a {
		// Written so that NaN fails: a NaN difference is neither <= tol nor > tol.
		if !(math32.Abs(a[i]-sign*b[i]) <= tol) {
			return false
		}
	}
	return true
}

func embed(r Matrix3x3) map[string]interface{ Quaternion() vecTypes.Quaternion } {
	return map[string]interface{ Quaternion() vecTypes.Quaternion }{
		"Matrix3x3": r,
		"Matrix4x4": Matrix4x4{{r[0][0], r[0][1], r[0][2], 9}, {r[1][0], r[1][1], r[1][2], 8}, {r[2][0], r[2][1], r[2][2], 7}, {0, 0, 0, 1}},
		"Matrix3x4": Matrix3x4{{r[0][0], r[0][1], r[0][2], 9}, {r[1][0], r[1][1], r[1][2], 8}, {r[2][0], r[2][1], r[2][2], 7}},
		"Matrix4x3": Matrix4x3{{r[0][0], r[0][1], r[0][2]}, {r[1][0], r[1][1], r[1][2]}, {r[2][0], r[2][1], r[2][2]}, {5, 6, 7}},
	}
}

// Quaternion inverts Orientation on every fixed type; the 4x4, 3x4 and 4x3 read
// the upper-left 3x3 block and ignore the translation.
func TestFixedQuaternionInvertsOrientation(t *testing.T) {
	for name, q := range rotations() {
		r := Matrix3x3{}.Orientation(q).(Matrix3x3)
		for typ, m := range embed(r) {
			got := quatOf(t, m.Quaternion())
			if !sameRotation(got, q, 1e-6) {
				t.Errorf("%s of %s: Quaternion() = %v, want %v up to sign", typ, name, got, q)
			}
		}
	}
}

// Characterization, not a contract. The slice Matrix.Quaternion returns the
// conjugate of what the fixed types return, i.e. the opposite rotation sense;
// the suspected cause is the sign of its vector terms (m12-m21 where Orientation
// implies m21-m12, mat.go). That is the owner's B item (S-048/slice sign). This
// test records today's difference so a change to either side is noticed; when
// the slice is fixed it should be deleted, not kept green.
func TestSliceQuaternionIsConjugateOfFixed_KnownDiscrepancy(t *testing.T) {
	for name, q := range rotations() {
		r := Matrix3x3{}.Orientation(q).(Matrix3x3)
		s := New(3, 3)
		for i := 0; i < 3; i++ {
			copy(s[i], r[i][:])
		}
		fixed := quatOf(t, r.Quaternion())
		slice := quatOf(t, s.Quaternion())
		conj := vec.Quaternion{-fixed[0], -fixed[1], -fixed[2], fixed[3]}
		if !sameRotation(slice, conj, 1e-6) {
			t.Errorf("%s: slice %v, conjugate of fixed %v", name, slice, conj)
		}
	}
}
