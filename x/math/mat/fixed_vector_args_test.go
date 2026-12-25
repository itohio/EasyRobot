package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
	"github.com/stretchr/testify/require"
)

// vecForm is the way a vector is passed: as the vec.VectorN value, as a pointer to it, or as a slice-backed vec.Vector.
type vecForm int

const (
	asValue vecForm = iota
	asPointer
	asSlice
)

// vecForms returns a function that makes the vector v in each of the forms; slice is v as a vec.Vector.
func vecForms[T any](v T, slice vec.Vector) func(vecForm) vecTypes.Vector {
	return func(f vecForm) vecTypes.Vector {
		switch f {
		case asPointer:
			return any(&v).(vecTypes.Vector)
		case asSlice:
			return slice
		}
		return any(v).(vecTypes.Vector)
	}
}

// vectorArgCase is a call of one method of a fixed-size matrix that takes a vector, with the vector in the given form.
type vectorArgCase struct {
	name string
	call func(vecForm) any
}

// vectorCasesOf lists the methods of m that take a vector. row, col and diag make a vector of the length of a row, of a
// column and of the diagonal of m; other is a matrix of m's type, for MulDiag.
func vectorCasesOf(name string, m, other matTypes.Matrix, row, col, diag func(vecForm) vecTypes.Vector) []vectorArgCase {
	return []vectorArgCase{
		{name + ".SetRow", func(f vecForm) any { return m.SetRow(1, row(f)) }},
		{name + ".SetCol", func(f vecForm) any { return m.SetCol(1, col(f)) }},
		{name + ".SetColFromRow", func(f vecForm) any { return m.SetColFromRow(1, 0, col(f)) }},
		{name + ".SetDiagonal", func(f vecForm) any { return m.SetDiagonal(diag(f)) }},
		{name + ".MulDiag", func(f vecForm) any { return m.MulDiag(other, row(f)) }},
		{name + ".MulVec", func(f vecForm) any { return m.MulVec(row(f), nil) }},
		{name + ".MulVecT", func(f vecForm) any { return m.MulVecT(col(f), nil) }},
	}
}

func fixedVectorArgCases() []vectorArgCase {
	v2, v3 := vecForms(vec.Vector2D{1, 2}, vec.Vector{1, 2}), vecForms(vec.Vector3D{1, 2, 3}, vec.Vector{1, 2, 3})
	v4 := vecForms(vec.Vector4D{1, 2, 3, 4}, vec.Vector{1, 2, 3, 4})
	var cases []vectorArgCase
	cases = append(cases, vectorCasesOf("Matrix2x2", invFill2x2(1), invFill2x2(2), v2, v2, v2)...)
	cases = append(cases, vectorCasesOf("Matrix3x3", invFill3x3(1), invFill3x3(2), v3, v3, v3)...)
	cases = append(cases, vectorCasesOf("Matrix4x4", invFill4x4(1), invFill4x4(2), v4, v4, v4)...)
	cases = append(cases, vectorCasesOf("Matrix3x4", invFill3x4(1), invFill3x4(2), v4, v3, v3)...)
	cases = append(cases, vectorCasesOf("Matrix4x3", invFill4x3(1), invFill4x3(2), v3, v4, v3)...)
	return cases
}

// valueOnlyVectorArgs are the methods that take the vector as a value only: a pointer would cost Matrix4x4.MulVec and
// MulVecT about 2-4 % on the value path (one more zeroing store, and the inliner's budget leaves no room to move the
// pointer case out of line), measured against the value-only methods of main.
var valueOnlyVectorArgs = map[string]bool{"Matrix4x4.MulVec": true, "Matrix4x4.MulVecT": true}

// Every method of the fixed matrices that takes a vector takes it as a value or as a pointer, and answers the same;
// except the value-only ones.
func TestFixedMatricesTakePointerVectorArguments(t *testing.T) {
	for _, c := range fixedVectorArgCases() {
		if valueOnlyVectorArgs[c.name] {
			continue
		}
		t.Run(c.name, func(t *testing.T) {
			var want, got any
			require.Nil(t, panicOf(func() { want = c.call(asValue) }), "the value panicked")
			require.Nil(t, panicOf(func() { got = c.call(asPointer) }), "the pointer panicked")
			require.Equal(t, want, got)
		})
	}
}

// The value-only methods take the vector as a value and refuse a pointer with a panic.
func TestValueOnlyVectorArgumentsRefuseAPointer(t *testing.T) {
	seen := 0
	for _, c := range fixedVectorArgCases() {
		if !valueOnlyVectorArgs[c.name] {
			continue
		}
		seen++
		t.Run(c.name, func(t *testing.T) {
			require.Nil(t, panicOf(func() { c.call(asValue) }), "the value panicked")
			require.NotNil(t, panicOf(func() { c.call(asPointer) }), "the pointer was accepted")
		})
	}
	require.Equal(t, len(valueOnlyVectorArgs), seen)
}

// A vector of a type that is neither the matrix's own vec.VectorN nor a pointer to it is still refused with a panic.
func TestFixedMatricesRefuseVectorsOfAnotherType(t *testing.T) {
	for _, c := range fixedVectorArgCases() {
		t.Run(c.name, func(t *testing.T) {
			require.NotNil(t, panicOf(func() { c.call(asSlice) }))
		})
	}
}

// A pointer operand costs no allocation where the value operand costs none: the call is inlined, the pointer does not
// escape and the result is asserted back at once.
func TestFixedVectorPointerArgumentsAllocateNothingWhenTheResultStaysLocal(t *testing.T) {
	m2, m3, m4, m34, m43 := invFill2x2(1), invFill3x3(1), invFill4x4(1), invFill3x4(1), invFill4x3(1)
	v2, v3, v4 := vec.Vector2D{1, 2}, vec.Vector3D{1, 2, 3}, vec.Vector4D{1, 2, 3, 4}
	requireNoAllocations(t, map[string]func(){
		"Matrix2x2.MulVec (pointer)":      func() { zeroAllocAcc += m2.MulVec(&v2, nil).(vec.Vector2D)[0] },
		"Matrix2x2.MulVecT (pointer)":     func() { zeroAllocAcc += m2.MulVecT(&v2, nil).(vec.Vector2D)[0] },
		"Matrix2x2.SetDiagonal (pointer)": func() { zeroAllocAcc += m2.SetDiagonal(&v2).(Matrix2x2)[0][0] },
		"Matrix3x3.MulVec (pointer)":      func() { zeroAllocAcc += m3.MulVec(&v3, nil).(vec.Vector3D)[0] },
		"Matrix3x3.MulVecT (pointer)":     func() { zeroAllocAcc += m3.MulVecT(&v3, nil).(vec.Vector3D)[0] },
		"Matrix3x3.SetDiagonal (pointer)": func() { zeroAllocAcc += m3.SetDiagonal(&v3).(Matrix3x3)[0][0] },
		"Matrix4x4.SetDiagonal (pointer)": func() { zeroAllocAcc += m4.SetDiagonal(&v4).(Matrix4x4)[0][0] },
		"Matrix3x4.MulVec (pointer)":      func() { zeroAllocAcc += m34.MulVec(&v4, nil).(vec.Vector3D)[0] },
		"Matrix3x4.MulVecT (pointer)":     func() { zeroAllocAcc += m34.MulVecT(&v3, nil).(vec.Vector4D)[0] },
		"Matrix3x4.SetDiagonal (pointer)": func() { zeroAllocAcc += m34.SetDiagonal(&v3).(Matrix3x4)[0][0] },
		"Matrix4x3.MulVec (pointer)":      func() { zeroAllocAcc += m43.MulVec(&v3, nil).(vec.Vector4D)[0] },
		"Matrix4x3.MulVecT (pointer)":     func() { zeroAllocAcc += m43.MulVecT(&v4, nil).(vec.Vector3D)[0] },
		"Matrix4x3.SetDiagonal (pointer)": func() { zeroAllocAcc += m43.SetDiagonal(&v3).(Matrix4x3)[0][0] },
	})
}
