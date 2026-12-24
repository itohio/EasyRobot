package iter

import (
	st "github.com/itohio/EasyRobot/x/iter/st"
	"github.com/itohio/EasyRobot/x/types"
)

// ElemVecApplyUnaryStrided re-exports the single-threaded implementation of the vector apply functions.
func ElemVecApplyUnaryStrided[T types.Number](dst, src []T, n int, strideDst, strideSrc int, op func(T) T) {
	st.ElemVecApplyUnaryStrided(dst, src, n, strideDst, strideSrc, op)
}

// ElemVecApplyBinaryStrided calls st.ElemVecApplyBinaryStrided: dst[i] = op(a[i], b[i]) for n elements; each stride is the element step through its slice.
func ElemVecApplyBinaryStrided[T types.Number](dst, a, b []T, n int, strideDst, strideA, strideB int, op func(T, T) T) {
	st.ElemVecApplyBinaryStrided(dst, a, b, n, strideDst, strideA, strideB, op)
}

// ElemVecApplyTernaryStrided calls st.ElemVecApplyTernaryStrided: dst[i] = op(condition[i], a[i], b[i]) for n elements; each stride is the element step through its slice.
func ElemVecApplyTernaryStrided[T types.Number](dst, condition, a, b []T, n int, strideDst, strideCond, strideA, strideB int, op func(T, T, T) T) {
	st.ElemVecApplyTernaryStrided(dst, condition, a, b, n, strideDst, strideCond, strideA, strideB, op)
}

// ElemVecApplyUnaryScalarStrided calls st.ElemVecApplyUnaryScalarStrided: dst[i] = op(src[i], scalar) for n elements; strideDst and strideSrc are element steps.
func ElemVecApplyUnaryScalarStrided[T types.Number](dst, src []T, scalar T, n int, strideDst, strideSrc int, op func(T, T) T) {
	st.ElemVecApplyUnaryScalarStrided(dst, src, scalar, n, strideDst, strideSrc, op)
}

// ElemVecApplyBinaryScalarStrided calls st.ElemVecApplyBinaryScalarStrided: dst[i] = op(a[i], scalar) for n elements; strideDst and strideA are element steps.
func ElemVecApplyBinaryScalarStrided[T types.Number](dst, a []T, scalar T, n int, strideDst, strideA int, op func(T, T) T) {
	st.ElemVecApplyBinaryScalarStrided(dst, a, scalar, n, strideDst, strideA, op)
}

// ElemVecApplyTernaryScalarStrided calls st.ElemVecApplyTernaryScalarStrided: dst[i] = op(condition[i], a[i], scalar) for n elements; the strides are element steps.
func ElemVecApplyTernaryScalarStrided[T types.Number](dst, condition, a []T, scalar T, n int, strideDst, strideCond, strideA int, op func(T, T, T) T) {
	st.ElemVecApplyTernaryScalarStrided(dst, condition, a, scalar, n, strideDst, strideCond, strideA, op)
}
