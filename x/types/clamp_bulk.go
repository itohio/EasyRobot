// Bulk clamping to the integer ranges, contiguous and strided.

package types

import (
	"math"

	shp "github.com/itohio/EasyRobot/x/types/shape"
)

// clampBulk converts src[:n] into dst[:n]: what is at or above hi becomes dhi, what is below lo becomes dlo, the rest is
// converted as it is. It is the one loop of clampToInt8 ... clampToInt; they only name the bounds of their width.
// The bounds are given in the source type (U(math.MaxInt32) is not the same number as math.MaxInt32 for a float32:
// it is 2^31, one past the range) and so are compared there; hi itself is out of range or equal to dhi, so >= is exact.
func clampBulk[D Signed, U NumberReal](dst []D, src []U, n int, lo, hi U, dlo, dhi D) {
	if n == 0 {
		return
	}
	_ = dst[n-1] // Bounds check elimination hint
	_ = src[n-1] // Bounds check elimination hint
	for i := 0; i < n; i++ {
		val := src[i]
		if val >= hi {
			dst[i] = dhi
		} else if val < lo {
			dst[i] = dlo
		} else {
			dst[i] = D(val)
		}
	}
}

// clampToInt8 clamps n elements to int8 range [-128, 127].
// Generic over source types that need clamping (float32, float64, int16).
func clampToInt8[U ClampableToInt8](dst []int8, src []U, n int) {
	clampBulk(dst, src, n, U(math.MinInt8), U(math.MaxInt8), math.MinInt8, math.MaxInt8)
}

// clampToInt16 clamps n elements to int16 range [-32768, 32767].
// Generic over source types that need clamping (float32, float64).
func clampToInt16[U ClampableToInt16](dst []int16, src []U, n int) {
	clampBulk(dst, src, n, U(math.MinInt16), U(math.MaxInt16), math.MinInt16, math.MaxInt16)
}

// clampToInt32 clamps n elements to int32 range [-2147483648, 2147483647].
// Generic over source types that need clamping (float32, float64, int64).
func clampToInt32[U ClampableToInt32](dst []int32, src []U, n int) {
	clampBulk(dst, src, n, U(math.MinInt32), U(math.MaxInt32), math.MinInt32, math.MaxInt32)
}

// clampToInt64 clamps n elements to int64 range.
// Generic over source types that need clamping (float32, float64).
func clampToInt64[U ClampableToInt64](dst []int64, src []U, n int) {
	clampBulk(dst, src, n, U(int64(math.MinInt64)), U(int64(math.MaxInt64)), math.MinInt64, math.MaxInt64)
}

// clampToInt clamps n elements to int range.
// Generic over source types that need clamping (float32, float64, int64).
func clampToInt[U ClampableToInt](dst []int, src []U, n int) {
	clampBulk(dst, src, n, U(math.MinInt), U(math.MaxInt), math.MinInt, math.MaxInt)
}

// clampStrided is the strided form of clampBulk: it converts src into dst over shape, walking both with their strides,
// with what is above hi written as dhi and what is below lo as dlo. The whole iteration is in this one function, which
// clampToInt8Strided ... clampToIntStrided call with the bounds of their width.
// Uses an iterative walk of the dimensions instead of recursion for better performance.
func clampStrided[D Signed, U NumberReal](dst []D, src []U, shape []int, srcStrides, dstStrides []int, lo, hi U, dlo, dhi D) {
	ndims := len(shape)
	if ndims == 0 {
		return
	}

	indices := make([]int, ndims)
	dim := 0

	for {
		// Process current element if we've reached the leaf
		if dim == ndims {
			sIdx := shp.ComputeStrideOffset(indices, srcStrides)
			dIdx := shp.ComputeStrideOffset(indices, dstStrides)
			val := src[sIdx]
			if val >= hi {
				dst[dIdx] = dhi
			} else if val < lo {
				dst[dIdx] = dlo
			} else {
				dst[dIdx] = D(val)
			}

			// Backtrack to previous dimension
			dim--
			if dim < 0 {
				break
			}
			indices[dim]++
			continue
		}

		// Check if we've exhausted current dimension
		if indices[dim] >= shape[dim] {
			indices[dim] = 0
			dim--
			if dim < 0 {
				break
			}
			indices[dim]++
			continue
		}

		// Move to next dimension
		dim++
	}
}

// clampToInt8Strided clamps a strided copy to int8 range.
// Generic over source types that need clamping (float32, float64, int16).
func clampToInt8Strided[U ClampableToInt8](dst []int8, src []U, shape []int, srcStrides, dstStrides []int) {
	clampStrided(dst, src, shape, srcStrides, dstStrides, U(math.MinInt8), U(math.MaxInt8), math.MinInt8, math.MaxInt8)
}

// clampToInt16Strided clamps a strided copy to int16 range.
// Generic over source types that need clamping (float32, float64).
func clampToInt16Strided[U ClampableToInt16](dst []int16, src []U, shape []int, srcStrides, dstStrides []int) {
	clampStrided(dst, src, shape, srcStrides, dstStrides, U(math.MinInt16), U(math.MaxInt16), math.MinInt16, math.MaxInt16)
}

// clampToInt32Strided clamps a strided copy to int32 range.
// Generic over source types that need clamping (float32, float64).
func clampToInt32Strided[U ClampableToInt32](dst []int32, src []U, shape []int, srcStrides, dstStrides []int) {
	clampStrided(dst, src, shape, srcStrides, dstStrides, U(math.MinInt32), U(math.MaxInt32), math.MinInt32, math.MaxInt32)
}

// clampToInt64Strided clamps a strided copy to int64 range.
// Generic over source types that need clamping (float32, float64).
func clampToInt64Strided[U ClampableToInt64](dst []int64, src []U, shape []int, srcStrides, dstStrides []int) {
	clampStrided(dst, src, shape, srcStrides, dstStrides, U(int64(math.MinInt64)), U(int64(math.MaxInt64)), math.MinInt64, math.MaxInt64)
}

// clampToIntStrided clamps a strided copy to int range.
// Generic over source types that need clamping (float32, float64).
func clampToIntStrided[U ClampableToInt](dst []int, src []U, shape []int, srcStrides, dstStrides []int) {
	clampStrided(dst, src, shape, srcStrides, dstStrides, U(math.MinInt), U(math.MaxInt), math.MinInt, math.MaxInt)
}
