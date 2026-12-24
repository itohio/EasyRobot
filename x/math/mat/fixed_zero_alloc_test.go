package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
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

func TestFixedMulAndMulDiagAllocateNothingWhenTheResultStaysLocal(t *testing.T) {
	m2, o2 := invFill2x2(1), invFill2x2(2)
	m3, o3 := invFill3x3(1), invFill3x3(2)
	m4, o4 := invFill4x4(1), invFill4x4(2)
	m34, o34, r34 := invFill3x4(1), invFill3x4(2), invFill4x4(3)
	m43, o43, r43 := invFill4x3(1), invFill4x3(2), invFill3x3(3)
	var i4 matTypes.Matrix = o4
	requireNoAllocations(t, map[string]func(){
		"Matrix2x2.Mul (value)":     func() { zeroAllocAcc += m2.Mul(o2, o2).(Matrix2x2)[0][0] },
		"Matrix2x2.Mul (pointer)":   func() { zeroAllocAcc += m2.Mul(&o2, &o2).(Matrix2x2)[0][0] },
		"Matrix2x2.MulDiag (value)": func() { zeroAllocAcc += m2.MulDiag(o2, vec.Vector2D{1, 2}).(Matrix2x2)[0][0] },
		"Matrix3x3.Mul (value)":     func() { zeroAllocAcc += m3.Mul(o3, o3).(Matrix3x3)[0][0] },
		"Matrix3x3.Mul (pointer)":   func() { zeroAllocAcc += m3.Mul(&o3, &o3).(Matrix3x3)[0][0] },
		"Matrix3x3.MulDiag (value)": func() { zeroAllocAcc += m3.MulDiag(o3, vec.Vector3D{1, 2, 3}).(Matrix3x3)[0][0] },
		"Matrix4x4.Mul (value)":     func() { zeroAllocAcc += m4.Mul(o4, o4).(Matrix4x4)[0][0] },
		"Matrix4x4.Mul (interface)": func() { zeroAllocAcc += m4.Mul(i4, i4).(Matrix4x4)[0][0] },
		"Matrix4x4.Mul (pointer)":   func() { zeroAllocAcc += m4.Mul(&o4, &o4).(Matrix4x4)[0][0] },
		"Matrix4x4.MulDiag (value)": func() { zeroAllocAcc += m4.MulDiag(o4, vec.Vector4D{1, 2, 3, 4}).(Matrix4x4)[0][0] },
		"Matrix3x4.Mul (value)":     func() { zeroAllocAcc += m34.Mul(o34, r34).(Matrix3x4)[0][0] },
		"Matrix3x4.Mul (pointer)":   func() { zeroAllocAcc += m34.Mul(&o34, &r34).(Matrix3x4)[0][0] },
		"Matrix3x4.MulDiag (value)": func() { zeroAllocAcc += m34.MulDiag(o34, vec.Vector4D{1, 2, 3, 4}).(Matrix3x4)[0][0] },
		"Matrix4x3.Mul (value)":     func() { zeroAllocAcc += m43.Mul(o43, r43).(Matrix4x3)[0][0] },
		"Matrix4x3.Mul (pointer)":   func() { zeroAllocAcc += m43.Mul(&o43, &r43).(Matrix4x3)[0][0] },
		"Matrix4x3.MulDiag (value)": func() { zeroAllocAcc += m43.MulDiag(o43, vec.Vector3D{1, 2, 3}).(Matrix4x3)[0][0] },
	})
}

func TestFixedVectorProductsAndDivCAllocateNothingWhenTheResultStaysLocal(t *testing.T) {
	m3, m4 := invFill3x3(1), invFill4x4(1)
	m34, m43 := invFill3x4(1), invFill4x3(1)
	requireNoAllocations(t, map[string]func(){
		"Matrix3x3.DivC":   func() { zeroAllocAcc += m3.DivC(2).(Matrix3x3)[0][0] },
		"Matrix3x3.MulVec": func() { zeroAllocAcc += m3.MulVec(vec.Vector3D{1, 2, 3}, nil).(vec.Vector3D)[0] },
		"Matrix3x3.MulVecT": func() {
			zeroAllocAcc += m3.MulVecT(vec.Vector3D{1, 2, 3}, nil).(vec.Vector3D)[0]
		},
		"Matrix4x4.MulVec": func() { zeroAllocAcc += m4.MulVec(vec.Vector4D{1, 2, 3, 4}, nil).(vec.Vector4D)[0] },
		"Matrix4x4.MulVecT": func() {
			zeroAllocAcc += m4.MulVecT(vec.Vector4D{1, 2, 3, 4}, nil).(vec.Vector4D)[0]
		},
		"Matrix3x4.MulVec": func() { zeroAllocAcc += m34.MulVec(vec.Vector4D{1, 2, 3, 4}, nil).(vec.Vector3D)[0] },
		"Matrix3x4.MulVecT": func() {
			zeroAllocAcc += m34.MulVecT(vec.Vector3D{1, 2, 3}, nil).(vec.Vector4D)[0]
		},
		"Matrix4x3.MulVec": func() { zeroAllocAcc += m43.MulVec(vec.Vector3D{1, 2, 3}, nil).(vec.Vector4D)[0] },
		"Matrix4x3.MulVecT": func() {
			zeroAllocAcc += m43.MulVecT(vec.Vector4D{1, 2, 3, 4}, nil).(vec.Vector3D)[0]
		},
	})
}

func TestFixedRowAndColAllocateNothingWhenTheResultStaysLocal(t *testing.T) {
	m2, m3, m4 := invFill2x2(1), invFill3x3(1), invFill4x4(1)
	m34, m43 := invFill3x4(1), invFill4x3(1)
	requireNoAllocations(t, map[string]func(){
		"Matrix2x2.Row": func() { zeroAllocAcc += m2.Row(1).(vec.Vector2D)[0] },
		"Matrix2x2.Col": func() { zeroAllocAcc += m2.Col(1, nil).(vec.Vector2D)[0] },
		"Matrix3x3.Row": func() { zeroAllocAcc += m3.Row(1).(vec.Vector3D)[0] },
		"Matrix3x3.Col": func() { zeroAllocAcc += m3.Col(1, nil).(vec.Vector3D)[0] },
		"Matrix4x4.Row": func() { zeroAllocAcc += m4.Row(1).(vec.Vector4D)[0] },
		"Matrix4x4.Col": func() { zeroAllocAcc += m4.Col(1, nil).(vec.Vector4D)[0] },
		"Matrix3x4.Row": func() { zeroAllocAcc += m34.Row(1).(vec.Vector4D)[0] },
		"Matrix3x4.Col": func() { zeroAllocAcc += m34.Col(1, nil).(vec.Vector3D)[0] },
		"Matrix4x3.Row": func() { zeroAllocAcc += m43.Row(1).(vec.Vector3D)[0] },
		"Matrix4x3.Col": func() { zeroAllocAcc += m43.Col(1, nil).(vec.Vector4D)[0] },
	})
}

func TestFixedFlatAllocatesNothingWhenTheSliceStaysLocal(t *testing.T) {
	m4 := invFill4x4(1)
	requireNoAllocations(t, map[string]func(){
		"Matrix4x4.Flat": func() { zeroAllocAcc += m4.Flat()[5] },
	})
}
