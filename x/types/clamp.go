package types

import (
	"math"
)

// ClampToInt8Value clamps a single value to int8 range [-128, 127].
func ClampToInt8Value[U ClampableToInt8](v U) int8 {
	if v > U(math.MaxInt8) {
		return math.MaxInt8
	}
	if v < U(math.MinInt8) {
		return math.MinInt8
	}
	return int8(v)
}

// ClampToInt16Value clamps a single value to int16 range [-32768, 32767].
func ClampToInt16Value[U ClampableToInt16](v U) int16 {
	if v > U(math.MaxInt16) {
		return math.MaxInt16
	}
	if v < U(math.MinInt16) {
		return math.MinInt16
	}
	return int16(v)
}

// ClampToInt32Value clamps a single value to int32 range.
func ClampToInt32Value[U ClampableToInt32](v U) int32 {
	if v >= U(math.MaxInt32) { // for a float32, U(MaxInt32) is 2^31, already out of range: >= keeps it from reaching int32(v)
		return math.MaxInt32
	}
	if v < U(math.MinInt32) {
		return math.MinInt32
	}
	return int32(v)
}

// ClampToInt64Value clamps a single value to int64 range.
func ClampToInt64Value[U ClampableToInt64](v U) int64 {
	if v >= U(int64(math.MaxInt64)) { // for a float, U(MaxInt64) is 2^63, already out of range
		return math.MaxInt64
	}
	if v < U(int64(math.MinInt64)) {
		return math.MinInt64
	}
	return int64(v)
}

// CastClampedAny copies data from src to dst with type conversion.
// Supports conversion between float32, float64, int64, int, int32, int16, int8,
// uint8 and complex64 (complex to real keeps the real part; anything to uint8
// clamps to [0, 255]). Any other type returns nil.
// If srcData and dstData have the same type, performs direct copy.
// Both slices must have the same length.
// Returns dstData on success, nil on error.
func CastClampedAny(dstData, srcData any) any {
	if srcData == nil || dstData == nil {
		return nil
	}

	// Check if types match for fast path
	switch src := srcData.(type) {
	case []float32:
		if dst, ok := dstData.([]float32); ok {
			copy(dst, src)
			return dst
		}
	case []float64:
		if dst, ok := dstData.([]float64); ok {
			copy(dst, src)
			return dst
		}
	case []int:
		if dst, ok := dstData.([]int); ok {
			copy(dst, src)
			return dst
		}
	case []int64:
		if dst, ok := dstData.([]int64); ok {
			copy(dst, src)
			return dst
		}
	case []int32:
		if dst, ok := dstData.([]int32); ok {
			copy(dst, src)
			return dst
		}
	case []int16:
		if dst, ok := dstData.([]int16); ok {
			copy(dst, src)
			return dst
		}
	case []int8:
		if dst, ok := dstData.([]int8); ok {
			copy(dst, src)
			return dst
		}
	}

	// uint8 and complex64 are not NumberReal: they have their own conversions.
	if hasExtra(dstData) || hasExtra(srcData) {
		return castExtraAll(dstData, srcData)
	}

	// Different types: perform conversion
	return copyWithConversion(dstData, srcData)
}

// copyWithConversion performs type conversion between different types.
// Optimizes by copying the minimum of the two slice lengths to avoid bounds checks.
// Type switches happen once at dispatch, then generic functions handle the hot path.
func copyWithConversion(dstData, srcData any) any {
	switch dst := dstData.(type) {
	case []float64:
		return copyWithConversionInner(dst, srcData)
	case []float32:
		return copyWithConversionInner(dst, srcData)
	case []int64:
		return copyWithConversionInner(dst, srcData)
	case []int:
		return copyWithConversionInner(dst, srcData)
	case []int32:
		return copyWithConversionInner(dst, srcData)
	case []int16:
		return copyWithConversionInner(dst, srcData)
	case []int8:
		return copyWithConversionInner(dst, srcData)
	}
	return nil
}

// copyWithConversionInner dispatches on source type and calls specialized conversion functions.
// This eliminates all type switches from the hot path.
func copyWithConversionInner[T NumberReal](dst []T, srcData any) any {
	switch src := srcData.(type) {
	case []float64:
		return copyConvertNumeric(dst, src)
	case []float32:
		return copyConvertNumeric(dst, src)
	case []int64:
		return copyConvertNumeric(dst, src)
	case []int:
		return copyConvertNumeric(dst, src)
	case []int32:
		return copyConvertNumeric(dst, src)
	case []int16:
		return copyConvertNumeric(dst, src)
	case []int8:
		return copyConvertNumeric(dst, src)
	}
	return nil
}

// copyGeneric handles up-conversions and same-type conversions.
// Uses direct T(src) conversion - no clamping needed, no switches in hot path.
// Optimized to detect same type at compile time when possible.
func copyGeneric[T, U NumberReal](dst []T, src []U) []T {
	n := len(dst)
	if len(src) < n {
		n = len(src)
	}
	// Fast path: same type - use type assertion to check and use copy
	// This is optimized by the compiler when T == U
	switch d := any(dst).(type) {
	case []float64:
		if s, ok := any(src).([]float64); ok {
			copy(d, s[:n])
			return dst
		}
	case []float32:
		if s, ok := any(src).([]float32); ok {
			copy(d, s[:n])
			return dst
		}
	case []int64:
		if s, ok := any(src).([]int64); ok {
			copy(d, s[:n])
			return dst
		}
	case []int:
		if s, ok := any(src).([]int); ok {
			copy(d, s[:n])
			return dst
		}
	case []int32:
		if s, ok := any(src).([]int32); ok {
			copy(d, s[:n])
			return dst
		}
	case []int16:
		if s, ok := any(src).([]int16); ok {
			copy(d, s[:n])
			return dst
		}
	case []int8:
		if s, ok := any(src).([]int8); ok {
			copy(d, s[:n])
			return dst
		}
	}
	// Generic conversion: compiler optimizes T(src[i]) for each type combination
	// Bounds check elimination
	if n > 0 {
		_ = dst[n-1]
		_ = src[n-1]
	}
	for i := 0; i < n; i++ {
		dst[i] = T(src[i])
	}
	return dst
}
