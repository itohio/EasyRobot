package iter

import (
	st "github.com/itohio/EasyRobot/x/iter/st"
	"github.com/itohio/EasyRobot/x/types"
)

// ElemGreaterThan re-exports the single-threaded implementation of the comparison functions.
func ElemGreaterThan[T types.NumberReal](dst, a, b []T, n int) {
	st.ElemGreaterThan(dst, a, b, n)
}

// ElemGreaterThanStrided calls st.ElemGreaterThanStrided: writes 1 where a > b, else 0, over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemGreaterThanStrided[T types.NumberReal](dst, a, b []T, shape []int, stridesDst, stridesA, stridesB []int) {
	st.ElemGreaterThanStrided(dst, a, b, shape, stridesDst, stridesA, stridesB)
}

// ElemEqual calls st.ElemEqual: writes 1 where a[i] == b[i], else 0, for the first n elements.
func ElemEqual[T types.Number](dst, a, b []T, n int) {
	st.ElemEqual(dst, a, b, n)
}

// ElemEqualStrided calls st.ElemEqualStrided: writes 1 where a == b, else 0, over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemEqualStrided[T types.Number](dst, a, b []T, shape []int, stridesDst, stridesA, stridesB []int) {
	st.ElemEqualStrided(dst, a, b, shape, stridesDst, stridesA, stridesB)
}

// ElemLess calls st.ElemLess: writes 1 where a[i] < b[i], else 0, for the first n elements.
func ElemLess[T types.NumberReal](dst, a, b []T, n int) {
	st.ElemLess(dst, a, b, n)
}

// ElemLessStrided calls st.ElemLessStrided: writes 1 where a < b, else 0, over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemLessStrided[T types.NumberReal](dst, a, b []T, shape []int, stridesDst, stridesA, stridesB []int) {
	st.ElemLessStrided(dst, a, b, shape, stridesDst, stridesA, stridesB)
}

// ElemNotEqual calls st.ElemNotEqual: writes 1 where a[i] != b[i], else 0, for the first n elements.
func ElemNotEqual[T types.Number](dst, a, b []T, n int) {
	st.ElemNotEqual(dst, a, b, n)
}

// ElemNotEqualStrided calls st.ElemNotEqualStrided: writes 1 where a != b, else 0, over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemNotEqualStrided[T types.Number](dst, a, b []T, shape []int, stridesDst, stridesA, stridesB []int) {
	st.ElemNotEqualStrided(dst, a, b, shape, stridesDst, stridesA, stridesB)
}

// ElemLessEqual calls st.ElemLessEqual: writes 1 where a[i] <= b[i], else 0, for the first n elements.
func ElemLessEqual[T types.NumberReal](dst, a, b []T, n int) {
	st.ElemLessEqual(dst, a, b, n)
}

// ElemLessEqualStrided calls st.ElemLessEqualStrided: writes 1 where a <= b, else 0, over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemLessEqualStrided[T types.NumberReal](dst, a, b []T, shape []int, stridesDst, stridesA, stridesB []int) {
	st.ElemLessEqualStrided(dst, a, b, shape, stridesDst, stridesA, stridesB)
}

// ElemGreaterEqual calls st.ElemGreaterEqual: writes 1 where a[i] >= b[i], else 0, for the first n elements.
func ElemGreaterEqual[T types.NumberReal](dst, a, b []T, n int) {
	st.ElemGreaterEqual(dst, a, b, n)
}

// ElemGreaterEqualStrided calls st.ElemGreaterEqualStrided: writes 1 where a >= b, else 0, over shape with per-slice element strides; a strides slice whose length is not len(shape) means dense row-major.
func ElemGreaterEqualStrided[T types.NumberReal](dst, a, b []T, shape []int, stridesDst, stridesA, stridesB []int) {
	st.ElemGreaterEqualStrided(dst, a, b, shape, stridesDst, stridesA, stridesB)
}
