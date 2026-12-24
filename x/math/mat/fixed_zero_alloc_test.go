package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

var zeroAllocAcc float32

// requireNoAllocations runs each call and fails the test for one that allocates.
func requireNoAllocations(t *testing.T, calls map[string]func()) {
	t.Helper()
	for name, f := range calls {
		if n := testing.AllocsPerRun(100, f); n != 0 {
			t.Errorf("%s: %v allocations per call, want 0", name, n)
		}
	}
}

// A call on a fixed-size matrix whose result the caller asserts back to its concrete type at once allocates nothing,
// whether the operand is a value, a pointer or a Matrix held in an interface: the method is small enough to be inlined,
// so the box of the result stays on the caller's stack, and the operands do not escape. A result stored where the
// caller cannot see it is boxed on the heap, once: TestFixedResultsAreBoxedOnce. The tests below are the methods that
// are small enough, a group each.
func TestFixedAddSubTransposeAllocateNothingWhenTheResultStaysLocal(t *testing.T) {
	m2, o2 := invFill2x2(1), invFill2x2(2)
	m3, o3 := invFill3x3(1), invFill3x3(2)
	m4, o4 := invFill4x4(1), invFill4x4(2)
	m34, o34 := invFill3x4(1), invFill3x4(2)
	m43, o43 := invFill4x3(1), invFill4x3(2)
	var i2, i3, i4, i34, i43 matTypes.Matrix = o2, o3, o4, o34, o43
	requireNoAllocations(t, map[string]func(){
		"Matrix2x2.Add (value)":         func() { zeroAllocAcc += m2.Add(o2).(Matrix2x2)[0][0] },
		"Matrix2x2.Add (interface)":     func() { zeroAllocAcc += m2.Add(i2).(Matrix2x2)[0][0] },
		"Matrix2x2.Add (pointer)":       func() { zeroAllocAcc += m2.Add(&o2).(Matrix2x2)[0][0] },
		"Matrix2x2.Sub (value)":         func() { zeroAllocAcc += m2.Sub(o2).(Matrix2x2)[0][0] },
		"Matrix2x2.Transpose (value)":   func() { zeroAllocAcc += m2.Transpose(o2).(Matrix2x2)[0][0] },
		"Matrix2x2.Transpose (pointer)": func() { zeroAllocAcc += m2.Transpose(&o2).(Matrix2x2)[0][0] },
		"Matrix3x3.Add (value)":         func() { zeroAllocAcc += m3.Add(o3).(Matrix3x3)[0][0] },
		"Matrix3x3.Add (interface)":     func() { zeroAllocAcc += m3.Add(i3).(Matrix3x3)[0][0] },
		"Matrix3x3.Add (pointer)":       func() { zeroAllocAcc += m3.Add(&o3).(Matrix3x3)[0][0] },
		"Matrix3x3.Sub (value)":         func() { zeroAllocAcc += m3.Sub(o3).(Matrix3x3)[0][0] },
		"Matrix3x3.Transpose (value)":   func() { zeroAllocAcc += m3.Transpose(o3).(Matrix3x3)[0][0] },
		"Matrix3x3.Transpose (pointer)": func() { zeroAllocAcc += m3.Transpose(&o3).(Matrix3x3)[0][0] },
		"Matrix4x4.Add (value)":         func() { zeroAllocAcc += m4.Add(o4).(Matrix4x4)[0][0] },
		"Matrix4x4.Sub (pointer)":       func() { zeroAllocAcc += m4.Sub(&o4).(Matrix4x4)[0][0] },
		"Matrix4x4.Transpose (value)":   func() { zeroAllocAcc += m4.Transpose(o4).(Matrix4x4)[0][0] },
		"Matrix4x4.Transpose (interface)": func() {
			zeroAllocAcc += m4.Transpose(i4).(Matrix4x4)[0][0]
		},
		"Matrix4x4.Transpose (pointer)": func() { zeroAllocAcc += m4.Transpose(&o4).(Matrix4x4)[0][0] },
		"Matrix3x4.Add (interface)":     func() { zeroAllocAcc += m34.Add(i34).(Matrix3x4)[0][0] },
		"Matrix3x4.Transpose (value)":   func() { zeroAllocAcc += m34.Transpose(o34).(Matrix4x3)[0][0] },
		"Matrix4x3.Sub (interface)":     func() { zeroAllocAcc += m43.Sub(i43).(Matrix4x3)[0][0] },
		"Matrix4x3.Transpose (value)":   func() { zeroAllocAcc += m43.Transpose(o43).(Matrix3x4)[0][0] },
	})
}
