package iter

import (
	st "github.com/itohio/EasyRobot/x/iter/st"
	"github.com/itohio/EasyRobot/x/types"
)

// ElemApplyBinary re-exports the single-threaded implementation of the apply functions.
func ElemApplyBinary[T types.Number](dst, a, b []T, n int, op func(T, T) T) {
	st.ElemApplyBinary(dst, a, b, n, op)
}

// ElemApplyBinaryStrided calls st.ElemApplyBinaryStrided: dst[i] = op(a[i], b[i]) over shape with per-slice element strides; a strides slice whose length is not len(shape) (e.g. nil) means dense row-major.
func ElemApplyBinaryStrided[T types.Number](dst, a, b []T, shape []int, stridesDst, stridesA, stridesB []int, op func(T, T) T) {
	st.ElemApplyBinaryStrided(dst, a, b, shape, stridesDst, stridesA, stridesB, op)
}

// ElemApplyUnary calls st.ElemApplyUnary: dst[i] = op(src[i]) for the first n contiguous elements.
func ElemApplyUnary[T types.Number](dst, src []T, n int, op func(T) T) {
	st.ElemApplyUnary(dst, src, n, op)
}

// ElemApplyUnaryStrided calls st.ElemApplyUnaryStrided: dst[i] = op(src[i]) over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemApplyUnaryStrided[T types.Number](dst, src []T, shape []int, stridesDst, stridesSrc []int, op func(T) T) {
	st.ElemApplyUnaryStrided(dst, src, shape, stridesDst, stridesSrc, op)
}

// ElemApplyTernary calls st.ElemApplyTernary: dst[i] = op(condition[i], a[i], b[i]) for the first n contiguous elements.
func ElemApplyTernary[T types.Number](dst, condition, a, b []T, n int, op func(T, T, T) T) {
	st.ElemApplyTernary(dst, condition, a, b, n, op)
}

// ElemApplyTernaryStrided calls st.ElemApplyTernaryStrided: dst[i] = op(condition[i], a[i], b[i]) over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemApplyTernaryStrided[T types.Number](dst, condition, a, b []T, shape []int, stridesDst, stridesCond, stridesA, stridesB []int, op func(T, T, T) T) {
	st.ElemApplyTernaryStrided(dst, condition, a, b, shape, stridesDst, stridesCond, stridesA, stridesB, op)
}

// ElemApplyUnaryScalar calls st.ElemApplyUnaryScalar: dst[i] = op(src[i], scalar) for the first n contiguous elements.
func ElemApplyUnaryScalar[T types.Number](dst, src []T, scalar T, n int, op func(T, T) T) {
	st.ElemApplyUnaryScalar(dst, src, scalar, n, op)
}

// ElemApplyUnaryScalarStrided calls st.ElemApplyUnaryScalarStrided: dst[i] = op(src[i], scalar) over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemApplyUnaryScalarStrided[T types.Number](dst, src []T, scalar T, shape []int, stridesDst, stridesSrc []int, op func(T, T) T) {
	st.ElemApplyUnaryScalarStrided(dst, src, scalar, shape, stridesDst, stridesSrc, op)
}

// ElemApplyBinaryScalar calls st.ElemApplyBinaryScalar: dst[i] = op(a[i], scalar) for the first n contiguous elements.
func ElemApplyBinaryScalar[T types.Number](dst, a []T, scalar T, n int, op func(T, T) T) {
	st.ElemApplyBinaryScalar(dst, a, scalar, n, op)
}

// ElemApplyBinaryScalarStrided calls st.ElemApplyBinaryScalarStrided: dst[i] = op(a[i], scalar) over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemApplyBinaryScalarStrided[T types.Number](dst, a []T, scalar T, shape []int, stridesDst, stridesA []int, op func(T, T) T) {
	st.ElemApplyBinaryScalarStrided(dst, a, scalar, shape, stridesDst, stridesA, op)
}

// ElemApplyTernaryScalar calls st.ElemApplyTernaryScalar: dst[i] = op(condition[i], a[i], scalar) for the first n contiguous elements.
func ElemApplyTernaryScalar[T types.Number](dst, condition, a []T, scalar T, n int, op func(T, T, T) T) {
	st.ElemApplyTernaryScalar(dst, condition, a, scalar, n, op)
}

// ElemApplyTernaryScalarStrided calls st.ElemApplyTernaryScalarStrided: dst[i] = op(condition[i], a[i], scalar) over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemApplyTernaryScalarStrided[T types.Number](dst, condition, a []T, scalar T, shape []int, stridesDst, stridesCond, stridesA []int, op func(T, T, T) T) {
	st.ElemApplyTernaryScalarStrided(dst, condition, a, scalar, shape, stridesDst, stridesCond, stridesA, op)
}
