// The generic contiguous conversion: elemConvertGeneric dispatching over every source and destination type.

package st

import (
	. "github.com/itohio/EasyRobot/x/types/internal"
)

// elemConvertGeneric handles up-conversions and same-type conversions.
// Uses direct T(src) conversion - no clamping needed, no switches in hot path.
// Optimized to detect same type at compile time when possible.
func elemConvertGeneric[T, U Number](dst []T, src []U) []T {
	n := len(dst)
	if len(src) < n {
		n = len(src)
	}
	// Fast path: same type - use type assertion to check and use copy
	// This is optimized by the compiler when T == U
	switch d := any(dst).(type) {
	case []complex64:
		if s, ok := any(src).([]complex64); ok {
			copy(d[:n], s[:n])
			return dst
		}
	case []float64:
		if s, ok := any(src).([]float64); ok {
			copy(d[:n], s[:n])
			return dst
		}
	case []float32:
		if s, ok := any(src).([]float32); ok {
			copy(d[:n], s[:n])
			return dst
		}
	case []int64:
		if s, ok := any(src).([]int64); ok {
			copy(d[:n], s[:n])
			return dst
		}
	case []int:
		if s, ok := any(src).([]int); ok {
			copy(d[:n], s[:n])
			return dst
		}
	case []int32:
		if s, ok := any(src).([]int32); ok {
			copy(d[:n], s[:n])
			return dst
		}
	case []int16:
		if s, ok := any(src).([]int16); ok {
			copy(d[:n], s[:n])
			return dst
		}
	case []int8:
		if s, ok := any(src).([]int8); ok {
			copy(d[:n], s[:n])
			return dst
		}
	}

	// Use helpers for complex conversions to avoid type casts in hot path
	switch d := any(dst).(type) {
	case []complex64:
		// complex64 destination
		switch s := any(src).(type) {
		case []complex64:
			// Same type already handled above
		case []float64:
			CastToComplex(d[:n], s)
			return dst
		case []float32:
			CastToComplex(d[:n], s)
			return dst
		case []int64:
			CastToComplex(d[:n], s)
			return dst
		case []int:
			CastToComplex(d[:n], s)
			return dst
		case []int32:
			CastToComplex(d[:n], s)
			return dst
		case []int16:
			CastToComplex(d[:n], s)
			return dst
		case []int8:
			CastToComplex(d[:n], s)
			return dst
		}
	case []float64:
		switch s := any(src).(type) {
		case []complex64:
			// complex64 -> float64: extract real part (up-conversion, no clamping needed)
			CastFromComplex(d[:n], s)
			return dst
		case []float64:
			Cast[float64, float64](d[:n], s[:n])
			return dst
		case []float32:
			Cast[float64, float32](d[:n], s[:n])
			return dst
		case []int64:
			Cast[float64, int64](d[:n], s[:n])
			return dst
		case []int:
			Cast[float64, int](d[:n], s[:n])
			return dst
		case []int32:
			Cast[float64, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[float64, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[float64, int8](d[:n], s[:n])
			return dst
		}
	case []float32:
		switch s := any(src).(type) {
		case []complex64:
			// complex64 -> float32: extract real part (same range, no clamping needed but use function for consistency)
			CastFromComplex(d[:n], s)
			return dst
		case []float64:
			Cast[float32, float64](d[:n], s[:n])
			return dst
		case []float32:
			Cast[float32, float32](d[:n], s[:n])
			return dst
		case []int64:
			Cast[float32, int64](d[:n], s[:n])
			return dst
		case []int:
			Cast[float32, int](d[:n], s[:n])
			return dst
		case []int32:
			Cast[float32, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[float32, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[float32, int8](d[:n], s[:n])
			return dst
		}
	case []int64:
		switch s := any(src).(type) {
		case []complex64:
			clampToInt64FromComplex(d[:n], s, n)
			return dst
		case []float64:
			clampToInt64(d[:n], s, n)
			return dst
		case []float32:
			clampToInt64(d[:n], s, n)
			return dst
		case []int64:
			copy(d[:n], s[:n])
			return dst
		case []int:
			Cast[int64, int](d[:n], s[:n])
			return dst
		case []int32:
			Cast[int64, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[int64, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[int64, int8](d[:n], s[:n])
			return dst
		}
	case []int:
		switch s := any(src).(type) {
		case []complex64:
			// Use platform-specific clamping function
			elemConvertToInt(d[:n], s)
			return dst
		case []float64:
			Cast[int, float64](d[:n], s[:n])
			return dst
		case []float32:
			Cast[int, float32](d[:n], s[:n])
			return dst
		case []int64:
			Cast[int, int64](d[:n], s[:n])
			return dst
		case []int:
			Cast[int, int](d[:n], s[:n])
			return dst
		case []int32:
			Cast[int, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[int, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[int, int8](d[:n], s[:n])
			return dst
		}
	case []int32:
		switch s := any(src).(type) {
		case []complex64:
			clampToInt32FromComplex(d[:n], s, n)
			return dst
		case []float64:
			clampToInt32(d[:n], s, n)
			return dst
		case []float32:
			clampToInt32(d[:n], s, n)
			return dst
		case []int64:
			clampToInt32(d[:n], s, n)
			return dst
		case []int:
			clampToInt32(d[:n], s, n)
			return dst
		case []int32:
			copy(d[:n], s[:n])
			return dst
		case []int16:
			Cast[int32, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[int32, int8](d[:n], s[:n])
			return dst
		}
	case []int16:
		switch s := any(src).(type) {
		case []complex64:
			clampToInt16FromComplex(d[:n], s, n)
			return dst
		case []float64:
			clampToInt16(d[:n], s, n)
			return dst
		case []float32:
			clampToInt16(d[:n], s, n)
			return dst
		case []int64:
			clampToInt16(d[:n], s, n)
			return dst
		case []int:
			clampToInt16(d[:n], s, n)
			return dst
		case []int32:
			clampToInt16(d[:n], s, n)
			return dst
		case []int16:
			copy(d[:n], s[:n])
			return dst
		case []int8:
			Cast[int16, int8](d[:n], s[:n])
			return dst
		}
	case []int8:
		switch s := any(src).(type) {
		case []complex64:
			clampToInt8FromComplex(d[:n], s, n)
			return dst
		case []float64:
			clampToInt8(d[:n], s, n)
			return dst
		case []float32:
			clampToInt8(d[:n], s, n)
			return dst
		case []int64:
			clampToInt8(d[:n], s, n)
			return dst
		case []int:
			clampToInt8(d[:n], s, n)
			return dst
		case []int32:
			clampToInt8(d[:n], s, n)
			return dst
		case []int16:
			clampToInt8(d[:n], s, n)
			return dst
		case []int8:
			copy(d[:n], s[:n])
			return dst
		}
	}

	// Generic conversion: compiler optimizes T(src[i]) for each type combination
	// Skip if complex64 is involved (already handled above) - use type switch to avoid compiler error
	switch any(dst).(type) {
	case []complex64:
		return dst
	}
	switch any(src).(type) {
	case []complex64:
		return dst
	}
	// Bounds check elimination
	if n > 0 {
		_ = dst[n-1]
		_ = src[n-1]
	}
	// Generic conversion for NumericReal types only (complex64 already handled above)
	// This code path should only be reached for NumericReal <-> NumericReal conversions
	// Use explicit type handling to avoid generic constraint issues
	switch d := any(dst).(type) {
	case []float64:
		switch s := any(src).(type) {
		case []float64:
			Cast[float64, float64](d[:n], s[:n])
			return dst
		case []float32:
			Cast[float64, float32](d[:n], s[:n])
			return dst
		case []int64:
			Cast[float64, int64](d[:n], s[:n])
			return dst
		case []int:
			Cast[float64, int](d[:n], s[:n])
			return dst
		case []int32:
			Cast[float64, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[float64, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[float64, int8](d[:n], s[:n])
			return dst
		}
	case []float32:
		switch s := any(src).(type) {
		case []float64:
			Cast[float32, float64](d[:n], s[:n])
			return dst
		case []float32:
			Cast[float32, float32](d[:n], s[:n])
			return dst
		case []int64:
			Cast[float32, int64](d[:n], s[:n])
			return dst
		case []int:
			Cast[float32, int](d[:n], s[:n])
			return dst
		case []int32:
			Cast[float32, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[float32, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[float32, int8](d[:n], s[:n])
			return dst
		}
	case []int64:
		switch s := any(src).(type) {
		case []float64:
			clampToInt64(d[:n], s, n)
			return dst
		case []float32:
			clampToInt64(d[:n], s, n)
			return dst
		case []int64:
			copy(d[:n], s[:n])
			return dst
		case []int:
			Cast[int64, int](d[:n], s[:n])
			return dst
		case []int32:
			Cast[int64, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[int64, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[int64, int8](d[:n], s[:n])
			return dst
		}
	case []int:
		switch s := any(src).(type) {
		case []float64:
			// Use platform-specific clamping function
			elemConvertToInt(d[:n], s)
			return dst
		case []float32:
			// Use platform-specific clamping function
			elemConvertToInt(d[:n], s)
			return dst
		case []int64:
			// Use platform-specific clamping function (int64 may need clamping on 32-bit)
			elemConvertToInt(d[:n], s)
			return dst
		case []int:
			copy(d[:n], s[:n])
			return dst
		case []int32:
			Cast[int, int32](d[:n], s[:n])
			return dst
		case []int16:
			Cast[int, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[int, int8](d[:n], s[:n])
			return dst
		}
	case []int32:
		switch s := any(src).(type) {
		case []float64:
			clampToInt32(d[:n], s, n)
			return dst
		case []float32:
			clampToInt32(d[:n], s, n)
			return dst
		case []int64:
			clampToInt32(d[:n], s, n)
			return dst
		case []int:
			clampToInt32(d[:n], s, n)
			return dst
		case []int32:
			copy(d[:n], s[:n])
			return dst
		case []int16:
			Cast[int32, int16](d[:n], s[:n])
			return dst
		case []int8:
			Cast[int32, int8](d[:n], s[:n])
			return dst
		}
	case []int16:
		switch s := any(src).(type) {
		case []float64:
			clampToInt16(d[:n], s, n)
			return dst
		case []float32:
			clampToInt16(d[:n], s, n)
			return dst
		case []int64:
			clampToInt16(d[:n], s, n)
			return dst
		case []int:
			clampToInt16(d[:n], s, n)
			return dst
		case []int32:
			clampToInt16(d[:n], s, n)
			return dst
		case []int16:
			copy(d[:n], s[:n])
			return dst
		case []int8:
			Cast[int16, int8](d[:n], s[:n])
			return dst
		}
	case []int8:
		switch s := any(src).(type) {
		case []float64:
			clampToInt8(d[:n], s, n)
			return dst
		case []float32:
			clampToInt8(d[:n], s, n)
			return dst
		case []int64:
			clampToInt8(d[:n], s, n)
			return dst
		case []int:
			clampToInt8(d[:n], s, n)
			return dst
		case []int32:
			clampToInt8(d[:n], s, n)
			return dst
		case []int16:
			clampToInt8(d[:n], s, n)
			return dst
		case []int8:
			copy(d[:n], s[:n])
			return dst
		}
	}
	// Fallback: should not reach here for complex64 (handled above)
	return dst
}
