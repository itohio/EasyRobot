// Conversions to and from int32.

package st

import (
	"math"

	. "github.com/itohio/EasyRobot/x/types/internal"
)

// convertToInt32 dispatches to specific int32 conversion functions
func convertToInt32[U Number](dst []int32, src []U, n int) {
	if n == 0 {
		return
	}
	dst = dst[:n]
	src = src[:n]

	switch s := any(src).(type) {
	case []int32:
		copy(dst, s)
	case []int8:
		convertFromInt8ToInt32(dst, s)
	case []int16:
		convertFromInt16ToInt32(dst, s)
	case []int:
		convertToInt32FromInt(dst, s)
	case []float32:
		convertToInt32FromFloat32(dst, s)
	case []complex64:
		convertToInt32FromComplex64(dst, s)
	}
}

// convertToInt32FromFloat32 converts float32 [-1,1] to int32 (scaling only, no dithering needed)
func convertToInt32FromFloat32(dst []int32, src []float32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		val := src[i] * scaleFloat32ToInt32
		if val > float32(math.MaxInt32) {
			dst[i] = math.MaxInt32
		} else if val < float32(math.MinInt32) {
			dst[i] = math.MinInt32
		} else {
			dst[i] = int32(val)
		}
	}
}

// convertToInt32FromComplex64 converts complex64 to int32 (scaling only)
func convertToInt32FromComplex64(dst []int32, src []complex64) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		val := real(src[i]) // Extract real component
		scaled := val * scaleFloat32ToInt32
		if scaled > float32(math.MaxInt32) {
			dst[i] = math.MaxInt32
		} else if scaled < float32(math.MinInt32) {
			dst[i] = math.MinInt32
		} else {
			dst[i] = int32(scaled)
		}
	}
}

// convertFromInt32ToFloat32 converts int32 to float32 [-1,1] (scaling only)
func convertFromInt32ToFloat32(dst []float32, src []int32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = float32(src[i]) * scaleInt32ToFloat32
	}
}

// convertFromInt32ToComplex64 converts int32 to complex64 (scaling only)
func convertFromInt32ToComplex64(dst []complex64, src []int32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		val := float32(src[i]) * scaleInt32ToFloat32
		dst[i] = complex(val, 0)
	}
}
