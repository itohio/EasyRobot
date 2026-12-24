package types

import (
	st "github.com/itohio/EasyRobot/x/types/st"
)

// CastClamped re-exports the single-threaded implementation of the clamped conversion.
func CastClamped[T, U Number](dst []T, src []U, n int) {
	st.CastClamped(dst, src, n)
}

// CastClampedStrided re-exports st.CastClampedStrided: clamped conversion of src into dst over shape, with per-element
// strides for dst and src (nil means contiguous).
func CastClampedStrided[T, U Number](dst []T, src []U, shape []int, stridesDst, stridesSrc []int) {
	st.CastClampedStrided(dst, src, shape, stridesDst, stridesSrc)
}
