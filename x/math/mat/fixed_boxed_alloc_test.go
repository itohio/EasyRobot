package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

var zeroAllocSink matTypes.Matrix
var zeroAllocVecSink vecTypes.Vector

// A result that is stored where the caller cannot see it is boxed in the interface the method returns, on the
// heap: one allocation, the box, and none for an operand, whatever form the operand has. It is the one allocation
// the signatures force; it is what a caller that keeps the result as a matTypes.Matrix pays.
func TestFixedResultsAreBoxedOnce(t *testing.T) {
	m2, o2 := invFill2x2(1), invFill2x2(2)
	m3, o3 := invFill3x3(1), invFill3x3(2)
	m4, o4 := invFill4x4(1), invFill4x4(2)
	m34, o34, r34 := invFill3x4(1), invFill3x4(2), invFill4x4(3)
	var i4 matTypes.Matrix = o4
	for _, c := range []struct {
		name string
		f    func()
	}{
		{"Matrix2x2.Add (value)", func() { zeroAllocSink = m2.Add(o2) }},
		{"Matrix2x2.Sub (value)", func() { zeroAllocSink = m2.Sub(o2) }},
		{"Matrix2x2.Transpose (value)", func() { zeroAllocSink = m2.Transpose(o2) }},
		{"Matrix2x2.Mul (value)", func() { zeroAllocSink = m2.Mul(o2, o2) }},
		{"Matrix2x2.MulDiag (value)", func() { zeroAllocSink = m2.MulDiag(o2, vec.Vector2D{1, 2}) }},
		{"Matrix3x3.Add (value)", func() { zeroAllocSink = m3.Add(o3) }},
		{"Matrix3x3.Mul (pointer)", func() { zeroAllocSink = m3.Mul(&o3, &o3) }},
		{"Matrix4x4.Add (interface)", func() { zeroAllocSink = m4.Add(i4) }},
		{"Matrix4x4.Transpose (value)", func() { zeroAllocSink = m4.Transpose(o4) }},
		{"Matrix4x4.Mul (value)", func() { zeroAllocSink = m4.Mul(o4, o4) }},
		{"Matrix4x4.Mul (pointer)", func() { zeroAllocSink = m4.Mul(&o4, &o4) }},
		{"Matrix4x4.MulDiag (value)", func() { zeroAllocSink = m4.MulDiag(o4, vec.Vector4D{1, 2, 3, 4}) }},
		{"Matrix3x4.Mul (value)", func() { zeroAllocSink = m34.Mul(o34, r34) }},
		{"Matrix4x4.MulVec", func() { zeroAllocVecSink = m4.MulVec(vec.Vector4D{1, 2, 3, 4}, nil) }},
		{"Matrix3x3.Row", func() { zeroAllocVecSink = m3.Row(1) }},
	} {
		if n := testing.AllocsPerRun(100, c.f); n != 1 {
			t.Errorf("%s: %v allocations per call, want 1 (the box of the result)", c.name, n)
		}
	}
}

// Inverse into a pointer to a fixed-size matrix, which is how the filters call it, allocates nothing: the
// destination is not kept, not even by the text of the error it would return for a destination it cannot use.
func TestFixedInverseIntoAPointerAllocatesNothing(t *testing.T) {
	m2, m3, m4 := Matrix2x2{{2, 1}, {1, 3}}, invFill3x3(1), invFill4x4(1)
	m3[0][0], m4[0][0], m4[1][1], m4[2][2], m4[3][3] = 9, 9, 9, 9, 9
	for _, c := range []struct {
		name string
		f    func()
	}{
		{"Matrix2x2", func() {
			var d Matrix2x2
			if err := m2.Inverse(&d); err != nil {
				panic(err)
			}
		}},
		{"Matrix3x3", func() {
			var d Matrix3x3
			if err := m3.Inverse(&d); err != nil {
				panic(err)
			}
		}},
		{"Matrix4x4", func() {
			var d Matrix4x4
			if err := m4.Inverse(&d); err != nil {
				panic(err)
			}
		}},
	} {
		if n := testing.AllocsPerRun(100, c.f); n != 0 {
			t.Errorf("%s.Inverse: %v allocations per call, want 0", c.name, n)
		}
	}
}
