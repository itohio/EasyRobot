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
	DT_UNKNOWN DataType = iota
	INT64               // 64-bit integer tensors
	C128                // 128-bit complex point tensors
	C64                 // 64-bit complex point tensors
	FP64                // 64-bit floating point tensors
	INT32               // 32-bit integer tensors
	FP32                // DTFP32 represents 32-bit floating point tensors (default)
	INT                 // native integer tensors 32bit or 64bit
	INT16               // 16-bit integer tensors
	FP16                // 16-bit floating point tensors
	INT8                // 8-bit integer tensors
	INT48               // 4-bit integer tensors unpacked into 8bit
	UINT8               // 8-bit unsigned tensors (image data)
)

// DataElementType is the type constraint for the data elements in the tensor.
type DataElementType interface {
	~float64 | ~float32 | ~int64 | ~int | ~int32 | ~int16 | ~int8
}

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
