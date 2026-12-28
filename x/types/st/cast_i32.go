//go:build 386 || arm || mips || mipsle

package st

import (
	. "github.com/itohio/EasyRobot/x/types/internal"
	. "github.com/itohio/EasyRobot/x/types/shape"

	"math"
)

// Built by the ports with a 32-bit int, listed in the build tag above and in convert_i32.go; every other port builds
// cast_i64.go and convert_i64.go. A port listed here whose int is wider stops the build: the array below has more than
// one element on a 64-bit int.
var _ [1]struct{} = [^uint(0) >> 31]struct{}{}

// elemConvertToInt handles conversions to int with clamping.
// Handles: float32/float64/int64/complex64 -> int (needs clamping)
func elemConvertToInt[U Number](dst []int, src []U) {
	n := min(len(src), len(dst))
	if n == 0 {
		return
	}
	switch s := any(src).(type) {
	case []complex64:
		// Direct conversion from complex64 to int with clamping (no allocations)
		clampToIntFromComplex(dst, s, n)
	case []float32:
		clampToInt(dst, s, n)
	case []float64:
		clampToInt(dst, s, n)
	case []int64:
		// On 32-bit platforms, int64 needs clamping
		clampToInt(dst, s, n)
	case []int32:
		// Use helper to avoid type casts in hot path
		Cast[int, int32](dst[:n], s[:n])
	case []int16:
		Cast[int, int16](dst[:n], s[:n])
	case []int8:
		Cast[int, int8](dst[:n], s[:n])
	case []int:
		// Same type, just copy
		copy(dst[:n], s[:n])
	}
}

// clampToIntFromComplex implements the hot path inner loop for clamping complex64 to int range.
// Extracts real part and clamps directly without allocations.
func clampToIntFromComplex(dst []int, src []complex64, n int) {
	if n == 0 {
		return
	}
	_ = dst[n-1]
	_ = src[n-1]
	for i := 0; i < n; i++ {
		val := float32(real(src[i]))
		// Direct clamping to avoid type conversion issues and improve performance
		if val > float32(math.MaxInt) {
			dst[i] = math.MaxInt
		} else if val < float32(math.MinInt) {
			dst[i] = math.MinInt
		} else {
			dst[i] = int(val)
		}
	}
}

// clampToInt implements the hot path inner loop for clamping to int range.
// Generic over source types that need clamping (float32, float64, int64).
func clampToInt[U ClampableToInt](dst []int, src []U, n int) {
	if n == 0 {
		return
	}
	_ = dst[n-1]
	_ = src[n-1]
	for i := 0; i < n; i++ {
		val := src[i]
		// Direct assignment to avoid type conversion issues and improve performance
		if val > U(math.MaxInt) {
			dst[i] = math.MaxInt
		} else if val < U(math.MinInt) {
			dst[i] = math.MinInt
		} else {
			dst[i] = int(val)
		}
	}
}

// elemConvertToIntStrided handles conversions to int with clamping.
func elemConvertToIntStrided[U Number](dst []int, src []U, shape []int, srcStrides, dstStrides []int) {
	switch s := any(src).(type) {
	case []complex64:
		clampToIntFromComplexStrided(dst, s, shape, srcStrides, dstStrides)
	case []float32:
		clampToIntStrided(dst, s, shape, srcStrides, dstStrides)
	case []float64:
		clampToIntStrided(dst, s, shape, srcStrides, dstStrides)
	case []int64:
		clampToIntStrided(dst, s, shape, srcStrides, dstStrides)
	}
}

// clampToIntFromComplexStrided implements the hot path for strided copying with clamping complex64 to int.
func clampToIntFromComplexStrided(dst []int, src []complex64, shape []int, srcStrides, dstStrides []int) {
	ndims := len(shape)
	if ndims == 0 {
		return
	}

	// Use stack-allocated arrays and AdvanceOffsets pattern
	var indicesStatic [MAX_DIMS]int
	var offsetsStatic [2]int
	indices := indicesStatic[:ndims]
	offsets := offsetsStatic[:2]
	for {
		// Hot path: extract real part and clamp
		val := float32(real(src[offsets[1]]))
		if val > float32(math.MaxInt) {
			dst[offsets[0]] = math.MaxInt
		} else if val < float32(math.MinInt) {
			dst[offsets[0]] = math.MinInt
		} else {
			dst[offsets[0]] = int(val)
		}
		if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
			break
		}
	}
}

// clampToIntStrided implements the hot path for strided copying with clamping to int.
// Generic over source types that need clamping (float32, float64, int64).
func clampToIntStrided[U ClampableToInt](dst []int, src []U, shape []int, srcStrides, dstStrides []int) {
	ndims := len(shape)
	if ndims == 0 {
		return
	}

	// Use stack-allocated arrays and AdvanceOffsets pattern
	var indicesStatic [MAX_DIMS]int
	var offsetsStatic [2]int
	indices := indicesStatic[:ndims]
	offsets := offsetsStatic[:2]
	for {
		// Hot path: use AdvanceOffsets pattern
		val := src[offsets[1]]
		if val > U(math.MaxInt) {
			dst[offsets[0]] = math.MaxInt
		} else if val < U(math.MinInt) {
			dst[offsets[0]] = math.MinInt
		} else {
			dst[offsets[0]] = int(val)
		}
		if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
			break
		}
	}
}

// clampToIntValue now uses helpers.ClampToIntValue
