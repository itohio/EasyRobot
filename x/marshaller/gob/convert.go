package gob

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// Conversion from gob structs back to domain types

// copiers holds, for every data type this package can hold, the function that checks gob data against a tensor of that
// type and copies it in. A type that is not here is not supported.
var copiers = map[tensor.DataType]func(t tensor.Tensor, data any) error{
	types.FP32:  copyAs[float32],
	types.FP64:  copyAs[float64],
	types.INT8:  copyAs[int8],
	types.INT48: copyAs[int8],
	types.INT16: copyAs[int16],
	types.INT32: copyAs[int32],
	types.INT64: copyAs[int64],
	types.INT:   copyAs[int],
	types.UINT8: copyAs[uint8],
	types.C64:   copyAs[complex64],
}

func unsupportedType(dtype tensor.DataType) error {
	return fmt.Errorf("unsupported tensor data type %d", dtype)
}

// gobToTensor builds the tensor gt describes. A gobTensor without a shape is the encoding of an empty tensor and gives
// nil. A data type this package does not hold, or data that does not fit the type and shape, is an error.
func gobToTensor(gt gobTensor, tensorFactory func(tensor.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	if len(gt.Shape) == 0 {
		return nil, nil
	}

	dtype := tensor.DataType(gt.DataType)
	shape := types.Shape(gt.Shape)
	copier, ok := copiers[dtype]
	if !ok {
		return nil, unsupportedType(dtype)
	}

	// Use provided tensor factory or default to tensor.New wrapped
	var t tensor.Tensor
	if tensorFactory != nil {
		t = tensorFactory(dtype, shape)
	} else {
		t = tensor.New(dtype, shape)
	}

	if err := copier(t, gt.Data); err != nil {
		return nil, err
	}
	return t, nil
}

// copyAs copies data into t's data when both are []T of the same length.
func copyAs[T any](t tensor.Tensor, data any) error {
	src, ok := data.([]T)
	if !ok {
		return fmt.Errorf("tensor data is %T, want %T", data, []T(nil))
	}
	dst, ok := t.Data().([]T)
	if !ok {
		return fmt.Errorf("tensor of shape %v holds %T, want %T", t.Shape(), t.Data(), []T(nil))
	}
	if len(src) != len(dst) {
		return fmt.Errorf("tensor data has %d elements, shape %v needs %d", len(src), t.Shape(), len(dst))
	}
	copy(dst, src)
	return nil
}

func gobToTensorWithConversion(gt gobTensor, destType tensor.DataType, tensorFactory func(tensor.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	if len(gt.Shape) == 0 {
		return nil, fmt.Errorf("empty tensor shape")
	}

	// First create the tensor with original type
	srcTensor, err := gobToTensor(gt, tensorFactory)
	if err != nil {
		return nil, err
	}
	if srcTensor == nil || srcTensor.Empty() {
		return nil, fmt.Errorf("failed to create source tensor")
	}

	// If no conversion needed, return as-is
	srcType := tensor.DataType(gt.DataType)
	if destType == 0 || destType == srcType {
		return srcTensor, nil
	}
	if _, ok := copiers[destType]; !ok {
		return nil, unsupportedType(destType)
	}

	// Create destination tensor
	shape := types.Shape(gt.Shape)
	var destTensor tensor.Tensor
	if tensorFactory != nil {
		destTensor = tensorFactory(destType, shape)
	} else {
		destTensor = tensor.New(destType, shape)
	}

	if err := convertData(destTensor.Data(), srcTensor.Data()); err != nil {
		return nil, err
	}
	return destTensor, nil
}

// realNumber lists the real element types a tensor holds.
type realNumber interface {
	~float32 | ~float64 | ~int8 | ~int16 | ~int32 | ~int64 | ~int | ~uint8
}

// convertData writes src into dst element by element with Go's conversions (a float is truncated toward zero into an
// integer type; a value outside the destination's range is whatever Go's conversion gives). A complex source only
// converts to a complex destination.
func convertData(dst, src any) error {
	switch s := src.(type) {
	case []float32:
		return convertFrom(dst, s)
	case []float64:
		return convertFrom(dst, s)
	case []int8:
		return convertFrom(dst, s)
	case []int16:
		return convertFrom(dst, s)
	case []int32:
		return convertFrom(dst, s)
	case []int64:
		return convertFrom(dst, s)
	case []int:
		return convertFrom(dst, s)
	case []uint8:
		return convertFrom(dst, s)
	case []complex64:
		d, ok := dst.([]complex64)
		if !ok {
			return fmt.Errorf("cannot convert complex to real")
		}
		copy(d, s)
		return nil
	}
	return fmt.Errorf("cannot convert from %T", src)
}

func convertFrom[S realNumber](dst any, src []S) error {
	switch d := dst.(type) {
	case []float32:
		fill(d, src)
	case []float64:
		fill(d, src)
	case []int8:
		fill(d, src)
	case []int16:
		fill(d, src)
	case []int32:
		fill(d, src)
	case []int64:
		fill(d, src)
	case []int:
		fill(d, src)
	case []uint8:
		fill(d, src)
	case []complex64:
		for i, v := range src {
			d[i] = complex(float32(v), 0)
		}
	default:
		return fmt.Errorf("cannot convert to %T", dst)
	}
	return nil
}

func fill[D, S realNumber](dst []D, src []S) {
	for i, v := range src {
		dst[i] = D(v)
	}
}
