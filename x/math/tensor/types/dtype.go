package types

import (
	"github.com/itohio/EasyRobot/x/math/primitive/c64"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/primitive/qi"
	"github.com/itohio/EasyRobot/x/math/primitive/qi16"
	"github.com/itohio/EasyRobot/x/math/primitive/qi32"
	"github.com/itohio/EasyRobot/x/math/primitive/qi64"
	"github.com/itohio/EasyRobot/x/math/primitive/qi8"
	"github.com/itohio/EasyRobot/x/math/primitive/qu8"
	"github.com/itohio/EasyRobot/x/types"
)

// DataType represents the underlying element type stored by a tensor.
type DataType uint8

const (
	// DT_UNKNOWN is the zero DataType, meaning no recognised element type.
	DT_UNKNOWN DataType = iota
	// INT64 is 64-bit signed integers ([]int64).
	INT64 // 64-bit integer tensors
	// C128 is 128-bit complex numbers; it has no pooled Go slice type here, so MakeTensorData returns nil for it.
	C128 // 128-bit complex point tensors
	// C64 is 64-bit complex numbers ([]complex64).
	C64 // 64-bit complex point tensors
	// FP64 is 64-bit floats ([]float64).
	FP64 // 64-bit floating point tensors
	// INT32 is 32-bit signed integers ([]int32).
	INT32 // 32-bit integer tensors
	// FP32 is 32-bit floats ([]float32).
	FP32 // DTFP32 represents 32-bit floating point tensors (default)
	// INT is the platform int, 32 or 64 bits ([]int).
	INT // native integer tensors 32bit or 64bit
	// INT16 is 16-bit signed integers ([]int16).
	INT16 // 16-bit integer tensors
	// FP16 is 16-bit floats; it has no Go slice type, so MakeTensorData returns nil for it.
	FP16 // 16-bit floating point tensors
	// INT8 is 8-bit signed integers ([]int8).
	INT8 // 8-bit integer tensors
	// INT48 is 4-bit integers stored unpacked in 8-bit elements ([]int8).
	INT48 // 4-bit integer tensors unpacked into 8bit
	// UINT8 is 8-bit unsigned integers ([]uint8), e.g. image data.
	UINT8 // 8-bit unsigned tensors (image data)
)

// DataElementType is the type constraint for the data elements in the tensor.
type DataElementType interface {
	~float64 | ~float32 | ~int64 | ~int | ~int32 | ~int16 | ~int8
}

// TypeFromData returns the DataType of a scalar or slice of float64, complex64, float32, int, int64, int32, int16 or
// int8, or of []uint8 (UINT8). It returns DT_UNKNOWN for any other type.
func TypeFromData(v any) DataType {
	switch any(v).(type) {
	case float64:
		return FP64
	case complex64:
		return C64
	case float32:
		return FP32
	case int:
		return INT
	case int64:
		return INT64
	case int32:
		return INT32
	case int16:
		return INT16
	case int8:
		return INT8
	case []float64:
		return FP64
	case []complex64:
		return C64
	case []float32:
		return FP32
	case []int16:
		return INT16
	case []int:
		return INT
	case []int32:
		return INT32
	case []int64:
		return INT64
	case []int8:
		return INT8
	case []uint8:
		return UINT8
	default:
		return DT_UNKNOWN
	}
}

// MakeTensorData returns a slice of size elements for dt, or nil if dt has no slice type (DT_UNKNOWN, C128, FP16).
// Pooled slices (every type except FP64) are not zeroed.
func MakeTensorData(dt DataType, size int) any {
	switch dt {
	case FP32:
		return fp32.Pool.Get(size)
	case FP64:
		return make([]float64, size)
	case C64:
		return c64.Pool.Get(size)
	case INT16:
		return qi16.Pool.Get(size)
	case INT:
		return qi.Pool.Get(size)
	case INT32:
		return qi32.Pool.Get(size)
	case INT64:
		return qi64.Pool.Get(size)
	case INT8:
		return qi8.Pool.Get(size)
	case INT48:
		return qi8.Pool.Get(size)
	case UINT8:
		return qu8.Pool.Get(size)
	default:
		return nil
	}
}

// ReleaseTensorData returns data to its pool if it is a pooled slice type. The caller must not use data afterwards.
// A nil, []float64 or unsupported value is ignored.
func ReleaseTensorData(data any) {
	if data == nil {
		return
	}

	switch buf := data.(type) {
	case []float32:
		fp32.Pool.Put(buf)
	case []complex64:
		c64.Pool.Put(buf)
	case []int16:
		qi16.Pool.Put(buf)
	case []int:
		qi.Pool.Put(buf)
	case []int32:
		qi32.Pool.Put(buf)
	case []int64:
		qi64.Pool.Put(buf)
	case []int8:
		qi8.Pool.Put(buf)
	case []uint8:
		qu8.Pool.Put(buf)
		// no pooling for uint8
	}
}

// CloneTensorDataTo returns a copy of data converted to dst, or nil when data is
// nil, is not a supported slice type, dst has no Go slice type (FP16, C128), or
// the conversion is not supported. It never returns zero-filled data for a
// failed conversion.
func CloneTensorDataTo(dst DataType, data any) any {
	if data == nil {
		return nil
	}
	size := 0
	switch d := data.(type) {
	case []float32:
		size = len(d)
	case []float64:
		size = len(d)
	case []complex64:
		size = len(d)
	case []int16:
		size = len(d)
	case []int:
		size = len(d)
	case []int32:
		size = len(d)
	case []int64:
		size = len(d)
	case []int8:
		size = len(d)
	case []uint8:
		size = len(d)
	default:
		return nil
	}

	newData := MakeTensorData(dst, size)
	if newData == nil {
		return nil
	}
	if types.CastClampedAny(newData, data) == nil {
		ReleaseTensorData(newData)
		return nil
	}
	return newData
}

// CloneTensorData returns a copy of data in its own element type, or nil if data is nil or unsupported.
func CloneTensorData(data any) any {
	if data == nil {
		return nil
	}
	return CloneTensorDataTo(TypeFromData(data), data)
}

// GetTensorData returns the tensor's data as T, or the zero T for a nil or empty tensor.
// Important: Passing in Tensor struct by value is expected.
func GetTensorData[T any](t Tensor) T {
	if t == nil || t.Empty() {
		var zero T
		return zero
	}
	data := t.Data()
	if data == nil {
		var zero T
		return zero
	}
	return data.(T)
}
