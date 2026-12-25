// Strided conversions to every destination type.

package st

import (
	"math"

	. "github.com/itohio/EasyRobot/x/types/internal"
	. "github.com/itohio/EasyRobot/x/types/shape"
)

// convertStrided dispatches to strided conversion functions
func convertStrided[T, U Number](dst []T, src []U, shape []int, srcStrides, dstStrides []int) {
	// Use AdvanceOffsets pattern from cast.go
	ndims := len(shape)
	if ndims == 0 {
		return
	}

	var indicesStatic [MAX_DIMS]int
	var offsetsStatic [2]int
	indices := indicesStatic[:ndims]
	offsets := offsetsStatic[:2]

	// Dispatch based on destination type
	switch d := any(dst).(type) {
	case []int8:
		convertStridedToInt8(d, src, shape, indices, offsets, srcStrides, dstStrides)
	case []int16:
		convertStridedToInt16(d, src, shape, indices, offsets, srcStrides, dstStrides)
	case []int32:
		convertStridedToInt32(d, src, shape, indices, offsets, srcStrides, dstStrides)
	case []float32:
		convertStridedToFloat32(d, src, shape, indices, offsets, srcStrides, dstStrides)
	case []complex64:
		convertStridedToComplex64(d, src, shape, indices, offsets, srcStrides, dstStrides)
	}
}

// convertStridedToInt8 handles strided conversion to int8
func convertStridedToInt8[U Number](dst []int8, src []U, shape []int, indices, offsets []int, srcStrides, dstStrides []int) {
	switch s := any(src).(type) {
	case []int8:
		for {
			dst[offsets[0]] = s[offsets[1]]
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	case []float32:
		rng := newXorshift64Star(0x123456789ABCDEF0)
		for {
			val := s[offsets[1]] * scaleFloat32ToInt8
			dither := tpdfDither(rng)
			result := val + dither
			if result > 127.0 {
				dst[offsets[0]] = 127
			} else if result < -128.0 {
				dst[offsets[0]] = -128
			} else {
				dst[offsets[0]] = int8(result)
			}
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	// Add other source types as needed
	}
}

// convertStridedToInt16 handles strided conversion to int16
func convertStridedToInt16[U Number](dst []int16, src []U, shape []int, indices, offsets []int, srcStrides, dstStrides []int) {
	switch s := any(src).(type) {
	case []int16:
		for {
			dst[offsets[0]] = s[offsets[1]]
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	case []float32:
		for {
			val := s[offsets[1]] * scaleFloat32ToInt16
			if val > 32767.0 {
				dst[offsets[0]] = 32767
			} else if val < -32768.0 {
				dst[offsets[0]] = -32768
			} else {
				dst[offsets[0]] = int16(val)
			}
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	// Add other source types as needed
	}
}

// convertStridedToInt32 handles strided conversion to int32
func convertStridedToInt32[U Number](dst []int32, src []U, shape []int, indices, offsets []int, srcStrides, dstStrides []int) {
	switch s := any(src).(type) {
	case []int32:
		for {
			dst[offsets[0]] = s[offsets[1]]
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	case []float32:
		for {
			val := s[offsets[1]] * scaleFloat32ToInt32
			if val > float32(math.MaxInt32) {
				dst[offsets[0]] = math.MaxInt32
			} else if val < float32(math.MinInt32) {
				dst[offsets[0]] = math.MinInt32
			} else {
				dst[offsets[0]] = int32(val)
			}
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	// Add other source types as needed
	}
}

// convertStridedToFloat32 handles strided conversion to float32
func convertStridedToFloat32[U Number](dst []float32, src []U, shape []int, indices, offsets []int, srcStrides, dstStrides []int) {
	switch s := any(src).(type) {
	case []float32:
		for {
			dst[offsets[0]] = s[offsets[1]]
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	case []int16:
		for {
			dst[offsets[0]] = float32(s[offsets[1]]) * scaleInt16ToFloat32
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	// Add other source types as needed
	}
}

// convertStridedToComplex64 handles strided conversion to complex64
func convertStridedToComplex64[U Number](dst []complex64, src []U, shape []int, indices, offsets []int, srcStrides, dstStrides []int) {
	switch s := any(src).(type) {
	case []complex64:
		for {
			dst[offsets[0]] = s[offsets[1]]
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	case []float32:
		for {
			dst[offsets[0]] = complex(s[offsets[1]], 0)
			if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
				break
			}
		}
	// Add other source types as needed
	}
}
