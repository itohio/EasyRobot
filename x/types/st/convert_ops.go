package st

import (
	"math"

	. "github.com/itohio/EasyRobot/x/types/internal"
)

// Type range constants for audio samples
const (
	// Scaling factors for conversion
	scaleInt8ToFloat32   = 1.0 / 127.0   // [-128, 127] -> [-1.0, 1.0]
	scaleInt16ToFloat32  = 1.0 / 32767.0 // [-32768, 32767] -> [-1.0, 1.0]
	scaleInt32ToFloat32  = 1.0 / 2147483647.0
	scaleFloat32ToInt8   = 127.0
	scaleFloat32ToInt16  = 32767.0
	scaleFloat32ToInt32  = 2147483647.0
)

// Function naming convention:
// - convertToXFromY: Converts TO destination type X FROM source type Y
//   Used in convertToX dispatcher for down-conversions and float32/complex64 sources
// - convertFromYToX: Converts FROM source type Y TO destination type X
//   Used in convertToX dispatcher for up-conversions (e.g., int8->int16, int16->int32)
// All functions are directly called by dispatchers - no redundant wrappers.

// convertToInt8 dispatches to specific int8 conversion functions
func convertToInt8[U Number](dst []int8, src []U, n int) {
	if n == 0 {
		return
	}
	dst = dst[:n]
	src = src[:n]

	switch s := any(src).(type) {
	case []int8:
		copy(dst, s)
	case []int16:
		convertToInt8FromInt16(dst, s)
	case []int32:
		convertToInt8FromInt32(dst, s)
	case []int:
		convertToInt8FromInt(dst, s)
	case []float32:
		convertToInt8FromFloat32(dst, s)
	case []complex64:
		convertToInt8FromComplex64(dst, s)
	}
}

// convertToInt8FromFloat32 converts float32 [-1,1] to int8 [-128,127] with dithering
func convertToInt8FromFloat32(dst []int8, src []float32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	// Initialize dither PRNG with seed based on first sample
	seed := uint64(0x123456789ABCDEF0)
	if len(src) > 0 {
		seed = uint64(math.Float32bits(src[0]))
	}
	rng := newXorshift64Star(seed)

	for i := range len(dst) {
		val := src[i]
		// Scale [-1,1] to [-128,127] range
		scaled := val * scaleFloat32ToInt8
		// Apply TPDF dither (±1 LSB)
		dither := tpdfDither(rng) // [-1, 1]
		result := scaled + dither
		
		// Clamp to int8 range
		if result > 127.0 {
			dst[i] = 127
		} else if result < -128.0 {
			dst[i] = -128
		} else {
			dst[i] = int8(result)
		}
	}
}

// convertToInt8FromInt16 converts int16 to int8 with dithering
func convertToInt8FromInt16(dst []int8, src []int16) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	// Initialize dither PRNG
	seed := uint64(0x123456789ABCDEF0)
	if len(src) > 0 {
		seed = uint64(src[0]) + 0x10000
	}
	rng := newXorshift64Star(seed)

	for i := range len(dst) {
		val := float32(src[i])
		// Scale from int16 range to int8 range
		scaled := val / 256.0 // Divide by 256 to scale down
		// Apply TPDF dither
		dither := tpdfDither(rng)
		result := scaled + dither
		
		// Clamp to int8 range
		if result > 127.0 {
			dst[i] = 127
		} else if result < -128.0 {
			dst[i] = -128
		} else {
			dst[i] = int8(result)
		}
	}
}

// convertToInt8FromInt32 converts int32 to int8 with dithering
func convertToInt8FromInt32(dst []int8, src []int32) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	// Initialize dither PRNG
	seed := uint64(0x123456789ABCDEF0)
	if len(src) > 0 {
		seed = uint64(src[0]) + 0x100000000
	}
	rng := newXorshift64Star(seed)

	for i := range len(dst) {
		val := float32(src[i])
		// Scale from int32 range to int8 range
		scaled := val / 16777216.0 // Divide by 2^24
		// Apply TPDF dither
		dither := tpdfDither(rng)
		result := scaled + dither
		
		// Clamp to int8 range
		if result > 127.0 {
			dst[i] = 127
		} else if result < -128.0 {
			dst[i] = -128
		} else {
			dst[i] = int8(result)
		}
	}
}

// convertToInt8FromInt is architecture-specific, see convert_i32.go and convert_i64.go

// convertToInt8FromComplex64 converts complex64 to int8 with dithering
func convertToInt8FromComplex64(dst []int8, src []complex64) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	// Initialize dither PRNG
	seed := uint64(0x123456789ABCDEF0)
	if len(src) > 0 {
		seed = uint64(math.Float32bits(real(src[0])))
	}
	rng := newXorshift64Star(seed)

	for i := range len(dst) {
		val := real(src[i]) // Extract real component
		// Scale [-1,1] to [-128,127] range
		scaled := val * scaleFloat32ToInt8
		// Apply TPDF dither
		dither := tpdfDither(rng)
		result := scaled + dither
		
		// Clamp to int8 range
		if result > 127.0 {
			dst[i] = 127
		} else if result < -128.0 {
			dst[i] = -128
		} else {
			dst[i] = int8(result)
		}
	}
}

// convertFromInt8ToFloat32 converts int8 [-128,127] to float32 [-1,1] (scaling only)
func convertFromInt8ToFloat32(dst []float32, src []int8) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = float32(src[i]) * scaleInt8ToFloat32
	}
}

// convertFromInt8ToInt16 converts int8 to int16 (scaling only, up-conversion)
func convertFromInt8ToInt16(dst []int16, src []int8) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = int16(src[i]) * 256 // Scale up by 256
	}
}

// convertFromInt8ToInt32 converts int8 to int32 (scaling only, up-conversion)
func convertFromInt8ToInt32(dst []int32, src []int8) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		dst[i] = int32(src[i]) * 16777216 // Scale up by 2^24
	}
}

// convertFromInt8ToComplex64 converts int8 to complex64 (scaling only)
func convertFromInt8ToComplex64(dst []complex64, src []int8) {
	if len(dst) == 0 {
		return
	}
	dst = dst[:len(src)]
	
	for i := range len(dst) {
		val := float32(src[i]) * scaleInt8ToFloat32
		dst[i] = complex(val, 0)
	}
}

// convertToInt16FromInt is architecture-specific, see convert_i32.go and convert_i64.go

// convertToInt32FromInt is architecture-specific, see convert_i32.go and convert_i64.go

// convertFromIntToFloat32 is architecture-specific, see convert_i32.go and convert_i64.go

// convertFromIntToComplex64 is architecture-specific, see convert_i32.go and convert_i64.go
