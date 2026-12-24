package iter

import (
	st "github.com/itohio/EasyRobot/x/iter/st"
	"github.com/itohio/EasyRobot/x/types"
)

// ElemMatApplyUnaryStrided re-exports the single-threaded implementation of the matrix apply functions.
func ElemMatApplyUnaryStrided[T types.Number](dst, src []T, rows, cols int, ldDst, ldSrc int, op func(T) T) {
	st.ElemMatApplyUnaryStrided(dst, src, rows, cols, ldDst, ldSrc, op)
}

// ElemMatApplyBinaryStrided calls st.ElemMatApplyBinaryStrided: dst[i,j] = op(a[i,j], b[i,j]) for a rows x cols matrix; ldDst, ldA and ldB are row strides in elements.
func ElemMatApplyBinaryStrided[T types.Number](dst, a, b []T, rows, cols int, ldDst, ldA, ldB int, op func(T, T) T) {
	st.ElemMatApplyBinaryStrided(dst, a, b, rows, cols, ldDst, ldA, ldB, op)
}

// ElemMatApplyTernaryStrided calls st.ElemMatApplyTernaryStrided: dst[i,j] = op(condition[i,j], a[i,j], b[i,j]); the ld arguments are per-slice row strides in elements.
func ElemMatApplyTernaryStrided[T types.Number](dst, condition, a, b []T, rows, cols int, ldDst, ldCond, ldA, ldB int, op func(T, T, T) T) {
	st.ElemMatApplyTernaryStrided(dst, condition, a, b, rows, cols, ldDst, ldCond, ldA, ldB, op)
}

// ElemMatApplyUnaryScalarStrided calls st.ElemMatApplyUnaryScalarStrided: dst[i,j] = op(src[i,j], scalar); ldDst and ldSrc are row strides in elements.
func ElemMatApplyUnaryScalarStrided[T types.Number](dst, src []T, scalar T, rows, cols int, ldDst, ldSrc int, op func(T, T) T) {
	st.ElemMatApplyUnaryScalarStrided(dst, src, scalar, rows, cols, ldDst, ldSrc, op)
}

// ElemMatApplyBinaryScalarStrided calls st.ElemMatApplyBinaryScalarStrided: dst[i,j] = op(a[i,j], scalar); ldDst and ldA are row strides in elements.
func ElemMatApplyBinaryScalarStrided[T types.Number](dst, a []T, scalar T, rows, cols int, ldDst, ldA int, op func(T, T) T) {
	st.ElemMatApplyBinaryScalarStrided(dst, a, scalar, rows, cols, ldDst, ldA, op)
}

// ElemMatApplyTernaryScalarStrided calls st.ElemMatApplyTernaryScalarStrided: dst[i,j] = op(condition[i,j], a[i,j], scalar); the ld arguments are row strides in elements.
func ElemMatApplyTernaryScalarStrided[T types.Number](dst, condition, a []T, scalar T, rows, cols int, ldDst, ldCond, ldA int, op func(T, T, T) T) {
	st.ElemMatApplyTernaryScalarStrided(dst, condition, a, scalar, rows, cols, ldDst, ldCond, ldA, op)
}
