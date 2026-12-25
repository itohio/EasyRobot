// Conversions to and from int16.

package st

import (
	"math"

	. "github.com/itohio/EasyRobot/x/types/internal"
)

// convertToInt16 dispatches to specific int16 conversion functions
func convertToInt16[U Number](dst []int16, src []U, n int) {
	if n == 0 {
		return
	}
	dst = dst[:n]
	src = src[:n]

	switch s := any(src).(type) {
	case []int16:
		copy(dst, s)
	case []int8:
		convertFromInt8ToInt16(dst, s)
	case []int32:
		convertToInt16FromInt32(dst, s)
	case []int:
		convertToInt16FromInt(dst, s)
	case []float32:
		convertToInt16FromFloat32(dst, s)
	case []complex64:
		convertToInt16FromComplex64(dst, s)
	}
}

// convertToInt16FromFloat32 converts float32 [-1,1] to int16 [-32768,32767] (no dithering needed)
func convertToInt16FromFloat32(dst []int16, src []float32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		val := src[i] * scaleFloat32ToInt16
		if val > 32767.0 {
			dst[i] = 32767
		} else if val < -32768.0 {
			dst[i] = -32768
		} else {
			dst[i] = int16(val)
		}
	}
}

// convertToInt16FromInt32 converts int32 to int16 with dithering
func convertToInt16FromInt32(dst []int16, src []int32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	// Initialize dither PRNG
	seed := uint64(0x123456789ABCDEF0)
	if len(src) > 0 {
		seed = uint64(src[0]) + 0x300000000
	}
	rng := newXorshift64Star(seed)

	for i := range len(dst) {
		val := float32(src[i])
		// Scale from int32 range to int16 range
		scaled := val / 65536.0 // Divide by 2^16
		// Apply TPDF dither
		dither := tpdfDither(rng)
		result := scaled + dither
		
		// Clamp to int16 range
		if result > 32767.0 {
			dst[i] = 32767
		} else if result < -32768.0 {
			dst[i] = -32768
		} else {
			dst[i] = int16(result)
		}
	}
}

// convertToInt16FromComplex64 converts complex64 to int16 with dithering
func convertToInt16FromComplex64(dst []int16, src []complex64) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	// Initialize dither PRNG
	seed := uint64(0x123456789ABCDEF0)
	if len(src) > 0 {
		seed = uint64(math.Float32bits(real(src[0]))) + 0x500000000
	}
	rng := newXorshift64Star(seed)

	for i := range len(dst) {
		val := real(src[i]) // Extract real component
		// Scale [-1,1] to [-32768,32767] range
		scaled := val * scaleFloat32ToInt16
		// Apply TPDF dither
		dither := tpdfDither(rng)
		result := scaled + dither
		
		// Clamp to int16 range
		if result > 32767.0 {
			dst[i] = 32767
		} else if result < -32768.0 {
			dst[i] = -32768
		} else {
			dst[i] = int16(result)
		}
	}
}

// convertFromInt16ToFloat32 converts int16 [-32768,32767] to float32 [-1,1] (scaling only)
func convertFromInt16ToFloat32(dst []float32, src []int16) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = float32(src[i]) * scaleInt16ToFloat32
	}
}

// convertFromInt16ToInt32 converts int16 to int32 (scaling only, up-conversion)
func convertFromInt16ToInt32(dst []int32, src []int16) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = int32(src[i]) * 65536 // Scale up by 2^16
	}
}

// convertFromInt16ToComplex64 converts int16 to complex64 (scaling only)
func convertFromInt16ToComplex64(dst []complex64, src []int16) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		val := float32(src[i]) * scaleInt16ToFloat32
		dst[i] = complex(val, 0)
	}
}
