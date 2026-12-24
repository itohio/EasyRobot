package types

import (
	st "github.com/itohio/EasyRobot/x/types/st"
)

// Convert re-exports st.Convert: converts the first n elements of src into dst, scaling between type ranges. n is
// reduced to the shorter of the two slices.
func Convert[T, U Number](dst []T, src []U, n int) {
	st.Convert(dst, src, n)
}

// ConvertStrided re-exports st.ConvertStrided: scaled conversion of src into dst over shape, with strides for dst and
// src (nil means contiguous).
func ConvertStrided[T, U Number](dst []T, src []U, shape []int, stridesDst, stridesSrc []int) {
	st.ConvertStrided(dst, src, shape, stridesDst, stridesSrc)
}
