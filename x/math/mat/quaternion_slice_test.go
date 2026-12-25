package mat

import "testing"

// The slice Matrix is the same Quaternion() as the fixed types in the Factorization interface: it inverts Orientation,
// as Matrix3x3.Quaternion does (Hamilton, active: R(q) v = q v q*).
func TestSliceQuaternionInvertsOrientation(t *testing.T) {
	defer deadline(t)()
	for name, q := range rotations() {
		r := Matrix3x3{}.Orientation(q).(Matrix3x3)
		s := New(3, 3)
		for i := 0; i < 3; i++ {
			copy(s[i], r[i][:])
		}
		if got := quatOf(t, s.Quaternion()); !sameRotation(got, q, 1e-6) {
			t.Errorf("%s: slice Quaternion() = %v, want %v up to sign", name, got, q)
		}
	}
}

// A 4x4 pose held as a slice Matrix reads the rotation of its upper-left 3x3 block, like Matrix4x4.Quaternion.
func TestSliceQuaternionOfAPoseMatchesFixed(t *testing.T) {
	defer deadline(t)()
	for name, q := range rotations() {
		fixed := Matrix4x4{}.Orientation(q).(Matrix4x4)
		fixed[0][3], fixed[1][3], fixed[2][3], fixed[3][3] = 4, 5, 6, 1
		s := New(4, 4)
		for i := 0; i < 4; i++ {
			copy(s[i], fixed[i][:])
		}
		want := quatOf(t, fixed.Quaternion())
		if got := quatOf(t, s.Quaternion()); !sameRotation(got, want, 1e-6) {
			t.Errorf("%s: slice Quaternion() = %v, fixed %v", name, got, want)
		}
	}
}
