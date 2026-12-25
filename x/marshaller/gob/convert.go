package gob

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// Conversion from gob structs back to domain types

func gobToTensor(gt gobTensor, tensorFactory func(types.DataType, types.Shape) types.Tensor) types.Tensor {
	if len(gt.Shape) == 0 {
		return nil
	}

	dtype := types.DataType(gt.DataType)
	shape := types.Shape(gt.Shape)

	// Use provided tensor factory or default to tensor.New wrapped
	var t types.Tensor
	if tensorFactory != nil {
		t = tensorFactory(dtype, shape)
	} else {
		t = tensor.New(dtype, shape)
	}

	copyGobData(t, dtype, gt.Data)
	return t
}

// copyGobData copies the gob struct's data into t. The data is already in the right type from gob decoding: data of
// another element type than dtype names, or of a dtype this does not handle, is left out and t stays as it was.
func copyGobData(t types.Tensor, dtype types.DataType, data any) {
	switch dtype {
	case types.FP32:
		copyAs[float32](t, data)
	case types.FP64:
		copyAs[float64](t, data)
	case types.INT8:
		copyAs[int8](t, data)
	case types.INT16:
		copyAs[int16](t, data)
	case types.INT32:
		copyAs[int32](t, data)
	case types.INT64:
		copyAs[int64](t, data)
	case types.INT:
		copyAs[int](t, data)
	case types.UINT8:
		copyAs[uint8](t, data)
	case types.C64:
		copyAs[complex64](t, data)
	}
}

// copyAs copies data into t's data when both are []T.
func copyAs[T any](t types.Tensor, data any) {
	if src, ok := data.([]T); ok {
		if dst, ok := t.Data().([]T); ok {
			copy(dst, src)
		}
	}
}

func gobToTensorWithConversion(gt gobTensor, destType types.DataType, tensorFactory func(types.DataType, types.Shape) types.Tensor) (types.Tensor, error) {
	if len(gt.Shape) == 0 {
		return nil, fmt.Errorf("empty tensor shape")
	}

	// First create the tensor with original type
	srcTensor := gobToTensor(gt, tensorFactory)
	if srcTensor == nil || srcTensor.Empty() {
		return nil, fmt.Errorf("failed to create source tensor")
	}

	// If no conversion needed, return as-is
	srcType := types.DataType(gt.DataType)
	if destType == 0 || destType == srcType {
		return srcTensor, nil
	}

	// Create destination tensor
	shape := types.Shape(gt.Shape)
	var destTensor types.Tensor
	if tensorFactory != nil {
		destTensor = tensorFactory(destType, shape)
	} else {
		destTensor = tensor.New(destType, shape)
	}

	// Copy with type conversion (element by element)
	size := srcTensor.Size()
	for i := 0; i < size; i++ {
		val := srcTensor.At(i)
		destTensor.SetAt(val, i)
	}

	return destTensor, nil
}
