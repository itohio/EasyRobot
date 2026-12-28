//go:build !(386 || arm || mips || mipsle)

package types

import (
	"math"
)

// Every port whose int is not 32 bits builds this file; the 32-bit ports (386, arm, mips, mipsle) are the exception
// listed in the build tag of clamp_i32.go, value_i32.go and internal/constraints_i32.go. A 32-bit port missing from
// that list stops the build here: the array below has no element on a 32-bit int.
var _ [1]struct{} = [^uint(0) >> 63]struct{}{}

// ClampToIntValue clamps a single value to int range (64-bit platform).
// On 64-bit platforms, only float32/float64 need clamping when converting to int.
func ClampToIntValue[U ClampableToInt](v U) int {
	if v >= U(math.MaxInt) { // U(MaxInt) rounds up to MaxInt+1 for a float: >= keeps that value out of int(v)
		return math.MaxInt
	}
	if v < U(math.MinInt) {
		return math.MinInt
	}
	return int(v)
}

// ClampToIntComplex clamps a complex value's real part to int range (64-bit platform).
// Only the real component is considered for clamping.
// The real part is a float32, which is clamped to the int range on every platform.
func ClampToIntComplex(v complex64) int {
	realPart := real(v)
	if realPart >= float32(math.MaxInt) { // float32(MaxInt) is MaxInt+1
		return math.MaxInt
	}
	if realPart < float32(math.MinInt) {
		return math.MinInt
	}
	return int(realPart)
}

// copyConvertToInt handles conversions to int with clamping.
// Handles: float32/float64 -> int (needs clamping)
func copyConvertToInt(dst []int, src any) []int {
	switch s := src.(type) {
	case []float32:
		n := len(dst)
		if len(s) < n {
			n = len(s)
		}
		if n > 0 {
			clampToInt(dst, s, n)
		}
	case []float64:
		n := len(dst)
		if len(s) < n {
			n = len(s)
		}
		if n > 0 {
			clampToInt(dst, s, n)
		}

	}
	return dst
}

// copyConvertNumeric dispatches to specialized functions only for down-conversions that need clamping.
// For up-conversions and same-type, uses generic function with direct T(src) conversion.
func copyConvertNumeric[T, U NumberReal](dst []T, src []U) any {
	// Check if this is a down-conversion that needs clamping
	// Down-conversions: float32/float64 -> int64/int32/int16/int8, int64 -> int32/int16/int8, int32 -> int16/int8, int16 -> int8
	switch d := any(dst).(type) {
	case []int64:
		// Check if source is larger (float32/float64) - needs clamping
		switch any(src).(type) {
		case []float32, []float64:
			return copyConvertToInt64(d, src)
		default:
			// int64->int64 or smaller->int64: direct conversion, no clamping
			return copyGeneric(dst, src)
		}
	case []int:
		// Check if source is larger (float32/float64/int64) - needs clamping
		switch any(src).(type) {
		case []float32, []float64:
			return copyConvertToInt(d, src)
		default:
			// int->int or smaller->int: direct conversion, no clamping
			return copyGeneric(dst, src)
		}
	case []int32:
		// Check if source is larger (float32/float64/int64) - needs clamping
		switch any(src).(type) {
		case []float32, []float64, []int64, []int:
			return copyConvertToInt32(d, src)
		default:
			// int32->int32 or smaller->int32: direct conversion, no clamping
			return copyGeneric(dst, src)
		}
	case []int16:
		// Check if source is larger (float32/float64/int64/int32) - needs clamping
		switch any(src).(type) {
		case []float32, []float64, []int64, []int32, []int:
			return copyConvertToInt16(d, src)
		default:
			// int16->int16 or int8->int16: direct conversion, no clamping
			return copyGeneric(dst, src)
		}
	case []int8:
		// Check if source is larger (float32/float64/int64/int32/int16) - needs clamping
		switch any(src).(type) {
		case []float32, []float64, []int64, []int32, []int16, []int:
			return copyConvertToInt8(d, src)
		default:
			// int8->int8: direct conversion, no clamping
			return copyGeneric(dst, src)
		}
	default:
		// For float32/float64: always direct conversion (up-conversion or same-type)
		return copyGeneric(dst, src)
	}
}

// copyConvertToInt32 handles conversions to int32 with clamping.
// Handles: float32/float64/int64 -> int32 (needs clamping)
// int32 -> int32 (same type, fast path)
// int16/int8 -> int32 (up-conversion, no clamping)
func copyConvertToInt32(dst []int32, src any) []int32 {
	switch s := src.(type) {
	case []float32:
		n := len(dst)
		if len(s) < n {
			n = len(s)
		}
		if n > 0 {
			clampToInt32(dst, s, n)
		}
	case []float64:
		n := len(dst)
		if len(s) < n {
			n = len(s)
		}
		if n > 0 {
			clampToInt32(dst, s, n)
		}
	case []int64:
		n := len(dst)
		if len(s) < n {
			n = len(s)
		}
		if n > 0 {
			clampToInt32(dst, s, n)
		}
	case []int:
		n := len(dst)
		if len(s) < n {
			n = len(s)
		}
		if n > 0 {
			clampToInt32(dst, s, n)
		}
	}
	return dst
}

// CastClampedValue converts a value from type T to type U with appropriate clamping.
// This is a naive implementation for single value conversion.
// Handles all conversions including clamping for down-conversions (e.g., float64 -> int8).
func CastClampedValue[T, U NumberReal](value T) (zeroU U) {
	switch any(zeroU).(type) {
	case float32, float64:
		return U(value)
	case int64:
		// Need to clamp if converting from larger types
		switch v := any(value).(type) {
		case float32:
			return U(ClampToInt64Value(v))
		case float64:
			return U(ClampToInt64Value(v))
		default:
			return U(value)
		}
	case int:
		// Need to clamp if converting from larger types
		switch v := any(value).(type) {
		case float32:
			return U(ClampToIntValue(v))
		case float64:
			return U(ClampToIntValue(v))
		default:
			return U(value)
		}
	case int32:
		// Need to clamp if converting from larger types
		switch v := any(value).(type) {
		case float32:
			return U(ClampToInt32Value(v))
		case float64:
			return U(ClampToInt32Value(v))
		case int64:
			return U(ClampToInt32Value(v))
		case int:
			return U(ClampToInt32Value(v))
		default:
			return U(value)
		}
	case int16:
		// Need to clamp if converting from larger types
		switch v := any(value).(type) {
		case float32:
			return U(ClampToInt16Value(v))
		case float64:
			return U(ClampToInt16Value(v))
		case int64:
			return U(ClampToInt16Value(v))
		case int:
			return U(ClampToInt16Value(v))
		case int32:
			return U(ClampToInt16Value(v))
		default:
			return U(value)
		}
	case int8:
		// Need to clamp if converting from larger types
		switch v := any(value).(type) {
		case float32:
			return U(ClampToInt8Value(v))
		case float64:
			return U(ClampToInt8Value(v))
		case int64:
			return U(ClampToInt8Value(v))
		case int:
			return U(ClampToInt8Value(v))
		case int32:
			return U(ClampToInt8Value(v))
		case int16:
			return U(ClampToInt8Value(v))
		default:
			return U(value)
		}
	default:
		return U(value)
	}
}
