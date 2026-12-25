// Conversions to float32 and complex64.

package st

import (
	. "github.com/itohio/EasyRobot/x/types/internal"
)

// convertToFloat32 dispatches to specific float32 conversion functions
func convertToFloat32[U Number](dst []float32, src []U, n int) {
	if n == 0 {
		return
	}
	dst = dst[:n]
	src = src[:n]

	switch s := any(src).(type) {
	case []float32:
		copy(dst, s)
	case []int8:
		convertFromInt8ToFloat32(dst, s)
	case []int16:
		convertFromInt16ToFloat32(dst, s)
	case []int32:
		convertFromInt32ToFloat32(dst, s)
	case []int:
		convertFromIntToFloat32(dst, s)
	case []complex64:
		convertFromComplex64ToFloat32(dst, s)
	}
}

// convertFromComplex64ToFloat32 converts complex64 to float32 (extract real component)
func convertFromComplex64ToFloat32(dst []float32, src []complex64) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = real(src[i]) // Extract real component, already in [-1,1] range
	}
}

// convertFromFloat32ToComplex64 converts float32 to complex64
func convertFromFloat32ToComplex64(dst []complex64, src []float32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = complex(src[i], 0)
	}
}

// convertToComplex64 dispatches to specific complex64 conversion functions
func convertToComplex64[U Number](dst []complex64, src []U, n int) {
	if n == 0 {
		return
	}
	dst = dst[:n]
	src = src[:n]

	switch s := any(src).(type) {
	case []complex64:
		copy(dst, s)
	case []int8:
		convertFromInt8ToComplex64(dst, s)
	case []int16:
		convertFromInt16ToComplex64(dst, s)
	case []int32:
		convertFromInt32ToComplex64(dst, s)
	case []int:
		convertFromIntToComplex64(dst, s)
	case []float32:
		convertFromFloat32ToComplex64(dst, s)
	}
}
