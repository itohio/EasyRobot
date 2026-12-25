// Strided clamped copy: CastClampedStridedAny and its same-type and converting paths.

package types

import (
	shp "github.com/itohio/EasyRobot/x/types/shape"
)

// CastClampedStridedAny copies data from src to dst element-by-element respecting strides.
// Supports data type conversion between different types.
// If srcData and dstData have the same type, performs direct copy.
// If types differ, uses copyWithStridesAndConversion for conversion.
func CastClampedStridedAny(dstData, srcData any, shape []int, dstStrides, srcStrides []int) {
	if srcData == nil || dstData == nil {
		return
	}

	if len(shape) == 0 {
		return
	}

	// Normalize strides
	var dstStridesBuf [shp.MAX_DIMS]int
	dstStrides = shp.EnsureStrides(dstStridesBuf[:], dstStrides, shape)
	var srcStridesBuf [shp.MAX_DIMS]int
	srcStrides = shp.EnsureStrides(srcStridesBuf[:], srcStrides, shape)

	// Check if types match for fast path
	switch src := srcData.(type) {
	case []float32:
		if dst, ok := dstData.([]float32); ok {
			CopyStridedShaped(dst, src, shape, dstStrides, srcStrides)
			return
		}
	case []float64:
		if dst, ok := dstData.([]float64); ok {
			// Same type: direct copy with strides
			copyWithStridesSameType(dst, src, shape, dstStrides, srcStrides)
			return
		}
	case []int64:
		if dst, ok := dstData.([]int64); ok {
			// Same type: direct copy with strides
			copyWithStridesSameType(dst, src, shape, dstStrides, srcStrides)
			return
		}
	case []int32:
		if dst, ok := dstData.([]int32); ok {
			// Same type: direct copy with strides
			copyWithStridesSameType(dst, src, shape, dstStrides, srcStrides)
			return
		}
	case []int16:
		if dst, ok := dstData.([]int16); ok {
			// Same type: direct copy with strides
			copyWithStridesSameType(dst, src, shape, dstStrides, srcStrides)
			return
		}
	case []int8:
		if dst, ok := dstData.([]int8); ok {
			// Same type: direct copy with strides
			copyWithStridesSameType(dst, src, shape, dstStrides, srcStrides)
			return
		}
	}

	// uint8 and complex64 are not NumberReal: they have their own conversions.
	if hasExtra(dstData) || hasExtra(srcData) {
		castExtraStrided(dstData, srcData, shape, dstStrides, srcStrides)
		return
	}

	// Different types: use copyWithStridesAndConversion for conversion with strides
	copyWithStridesAndConversion(srcData, dstData, shape, srcStrides, dstStrides)
}

// copyWithStridesSameType copies data element-by-element with strides for same type.
// Uses iterative approach instead of recursion for better performance.
func copyWithStridesSameType[T any](dst, src []T, shape []int, dstStrides, srcStrides []int) {
	ndims := len(shape)
	if ndims == 0 {
		return
	}

	indices := make([]int, ndims)
	dim := 0

	for {
		// Process current element if we've reached the leaf
		if dim == ndims {
			// Hot path: compute offsets and copy
			sIdx := shp.ComputeStrideOffset(indices, srcStrides)
			dIdx := shp.ComputeStrideOffset(indices, dstStrides)
			dst[dIdx] = src[sIdx]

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

// copyConvertNumericStrided dispatches to specialized functions only for down-conversions that need clamping.
// For up-conversions and same-type, uses generic function with direct T(src) conversion.
func copyConvertNumericStrided[T, U NumberReal](dst []T, src []U, shape []int, srcStrides, dstStrides []int) {
	// Check if this is a down-conversion that needs clamping
	switch d := any(dst).(type) {
	case []int64:
		// Check if source is larger (float32/float64) - needs clamping
		switch any(src).(type) {
		case []float32, []float64:
			copyConvertToInt64Strided(d, src, shape, srcStrides, dstStrides)
		default:
			// int64->int64 or smaller->int64: direct conversion, no clamping
			copyWithStridesGeneric(dst, src, shape, srcStrides, dstStrides)
		}
	case []int:
		// Check if source is larger - needs clamping
		switch any(src).(type) {
		case []float32, []float64:
			copyConvertToIntStrided(d, src, shape, srcStrides, dstStrides)
		default:
			// int->int or smaller->int: direct conversion, no clamping
			copyWithStridesGeneric(dst, src, shape, srcStrides, dstStrides)
		}
	case []int32:
		// Check if source is larger (float32/float64/int64/int) - needs clamping
		switch any(src).(type) {
		case []float32, []float64, []int64, []int:
			copyConvertToInt32Strided(d, src, shape, srcStrides, dstStrides)
		default:
			// int32->int32 or smaller->int32: direct conversion, no clamping
			copyWithStridesGeneric(dst, src, shape, srcStrides, dstStrides)
		}
	case []int16:
		// Check if source is larger (float32/float64/int64/int/int32) - needs clamping
		switch any(src).(type) {
		case []float32, []float64, []int64, []int, []int32:
			copyConvertToInt16Strided(d, src, shape, srcStrides, dstStrides)
		default:
			// int16->int16 or int8->int16: direct conversion, no clamping
			copyWithStridesGeneric(dst, src, shape, srcStrides, dstStrides)
		}
	case []int8:
		// Check if source is larger (float32/float64/int64/int/int32/int16) - needs clamping
		switch any(src).(type) {
		case []float32, []float64, []int64, []int, []int32, []int16:
			copyConvertToInt8Strided(d, src, shape, srcStrides, dstStrides)
		default:
			// int8->int8: direct conversion, no clamping
			copyWithStridesGeneric(dst, src, shape, srcStrides, dstStrides)
		}
	default:
		// For float32/float64: always direct conversion (up-conversion or same-type)
		copyWithStridesGeneric(dst, src, shape, srcStrides, dstStrides)
	}
}

// copyWithStridesAndConversionInner dispatches on source type and calls specialized conversion functions.
// This eliminates all type switches from the hot path.
func copyWithStridesAndConversionInner[T NumberReal](dst []T, srcData any, shape []int, srcStrides, dstStrides []int) {
	switch src := srcData.(type) {
	case []float64:
		copyConvertNumericStrided(dst, src, shape, srcStrides, dstStrides)
	case []float32:
		copyConvertNumericStrided(dst, src, shape, srcStrides, dstStrides)
	case []int64:
		copyConvertNumericStrided(dst, src, shape, srcStrides, dstStrides)
	case []int:
		copyConvertNumericStrided(dst, src, shape, srcStrides, dstStrides)
	case []int32:
		copyConvertNumericStrided(dst, src, shape, srcStrides, dstStrides)
	case []int16:
		copyConvertNumericStrided(dst, src, shape, srcStrides, dstStrides)
	case []int8:
		copyConvertNumericStrided(dst, src, shape, srcStrides, dstStrides)
	}
}

// copyWithStridesAndConversion copies data element-by-element with strides,
// performing type conversion with clamping only for down-conversions.
func copyWithStridesAndConversion(srcData, dstData any, shape []int, srcStrides, dstStrides []int) {
	// Dispatch based on destination type
	switch dst := dstData.(type) {
	case []float64:
		copyWithStridesAndConversionInner(dst, srcData, shape, srcStrides, dstStrides)
	case []float32:
		copyWithStridesAndConversionInner(dst, srcData, shape, srcStrides, dstStrides)
	case []int64:
		copyWithStridesAndConversionInner(dst, srcData, shape, srcStrides, dstStrides)
	case []int:
		copyWithStridesAndConversionInner(dst, srcData, shape, srcStrides, dstStrides)
	case []int32:
		copyWithStridesAndConversionInner(dst, srcData, shape, srcStrides, dstStrides)
	case []int16:
		copyWithStridesAndConversionInner(dst, srcData, shape, srcStrides, dstStrides)
	case []int8:
		copyWithStridesAndConversionInner(dst, srcData, shape, srcStrides, dstStrides)
	}
}
