// The generic strided conversion: elemConvertStridedGeneric dispatching over every source and destination type.

package st

import (
	. "github.com/itohio/EasyRobot/x/types/internal"
	. "github.com/itohio/EasyRobot/x/types/shape"
)

// elemConvertStridedGeneric copies with strides using direct conversion - no clamping needed.
// Handles up-conversions and same-type conversions.
// Generic over source and destination types to eliminate type switches in hot path.
func elemConvertStridedGeneric[T, U Number](dst []T, src []U, shape []int, srcStrides, dstStrides []int) {
	// Iterative approach using a stack to avoid recursion overhead
	ndims := len(shape)
	if ndims == 0 {
		return
	}

	// Skip if complex64 is involved (should be handled by specialized functions)
	switch any(dst).(type) {
	case []complex64:
		return
	}
	switch any(src).(type) {
	case []complex64:
		return
	}

	// Use stack-allocated arrays and AdvanceOffsets pattern
	var indicesStatic [MAX_DIMS]int
	var offsetsStatic [2]int
	indices := indicesStatic[:ndims]
	offsets := offsetsStatic[:2]
	// Handle each destination type explicitly to avoid generic constraint issues
	switch d := any(dst).(type) {
	case []float64:
		switch s := any(src).(type) {
		case []float64:
			for {
				d[offsets[0]] = float64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []float32:
			for {
				d[offsets[0]] = float64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int64:
			for {
				d[offsets[0]] = float64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int:
			for {
				d[offsets[0]] = float64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int32:
			for {
				d[offsets[0]] = float64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int16:
			for {
				d[offsets[0]] = float64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int8:
			for {
				d[offsets[0]] = float64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		}
	case []float32:
		switch s := any(src).(type) {
		case []float64:
			for {
				d[offsets[0]] = float32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []float32:
			for {
				d[offsets[0]] = float32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int64:
			for {
				d[offsets[0]] = float32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int:
			for {
				d[offsets[0]] = float32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int32:
			for {
				d[offsets[0]] = float32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int16:
			for {
				d[offsets[0]] = float32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int8:
			for {
				d[offsets[0]] = float32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		}
	case []int64:
		switch s := any(src).(type) {
		case []float64:
			for {
				d[offsets[0]] = int64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []float32:
			for {
				d[offsets[0]] = int64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int64:
			for {
				d[offsets[0]] = int64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int:
			for {
				d[offsets[0]] = int64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int32:
			for {
				d[offsets[0]] = int64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int16:
			for {
				d[offsets[0]] = int64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int8:
			for {
				d[offsets[0]] = int64(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		}
	case []int:
		switch s := any(src).(type) {
		case []float64:
			for {
				d[offsets[0]] = int(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []float32:
			for {
				d[offsets[0]] = int(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int64:
			for {
				d[offsets[0]] = int(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int:
			for {
				d[offsets[0]] = int(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int32:
			for {
				d[offsets[0]] = int(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int16:
			for {
				d[offsets[0]] = int(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int8:
			for {
				d[offsets[0]] = int(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		}
	case []int32:
		switch s := any(src).(type) {
		case []float64:
			for {
				d[offsets[0]] = int32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []float32:
			for {
				d[offsets[0]] = int32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int64:
			for {
				d[offsets[0]] = int32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int:
			for {
				d[offsets[0]] = int32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int32:
			for {
				d[offsets[0]] = int32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int16:
			for {
				d[offsets[0]] = int32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int8:
			for {
				d[offsets[0]] = int32(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		}
	case []int16:
		switch s := any(src).(type) {
		case []float64:
			for {
				d[offsets[0]] = int16(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []float32:
			for {
				d[offsets[0]] = int16(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int64:
			for {
				d[offsets[0]] = int16(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int:
			for {
				d[offsets[0]] = int16(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int32:
			for {
				d[offsets[0]] = int16(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int16:
			for {
				d[offsets[0]] = int16(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int8:
			for {
				d[offsets[0]] = int16(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		}
	case []int8:
		switch s := any(src).(type) {
		case []float64:
			for {
				d[offsets[0]] = int8(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []float32:
			for {
				d[offsets[0]] = int8(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int64:
			for {
				d[offsets[0]] = int8(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int:
			for {
				d[offsets[0]] = int8(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int32:
			for {
				d[offsets[0]] = int8(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int16:
			for {
				d[offsets[0]] = int8(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		case []int8:
			for {
				d[offsets[0]] = int8(s[offsets[1]])
				if !AdvanceOffsets(shape, indices, offsets, dstStrides, srcStrides) {
					break
				}
			}
			return
		}
	}
}
