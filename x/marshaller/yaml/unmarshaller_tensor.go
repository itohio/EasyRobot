// Converting YAML tensors and their slice data.

package yaml

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

func yamlToTensor(yt *yamlTensor, destType tensor.DataType, tensorFactory func(tensor.DataType, types.Shape) tensor.Tensor) (tensor.Tensor, error) {
	if yt == nil || len(yt.Shape) == 0 {
		return nil, fmt.Errorf("invalid tensor data")
	}

	dtype := stringToDtype(yt.DataType)
	shape := types.Shape(yt.Shape)

	// Create tensor
	var t tensor.Tensor
	if destType != 0 {
		t = tensorFactory(destType, shape)
	} else {
		t = tensorFactory(dtype, shape)
	}

	// Copy data from YAML
	dataSlice, ok := yt.Data.([]any)
	if !ok {
		return nil, fmt.Errorf("tensor data is %T, want a list of numbers", yt.Data)
	}
	if len(dataSlice) != t.Size() {
		return nil, fmt.Errorf("tensor shape %v holds %d elements, data has %d", shape, t.Size(), len(dataSlice))
	}
	for i, v := range dataSlice {
		var val float64
		switch v := v.(type) {
		case float64:
			val = v
		case float32:
			val = float64(v)
		case int:
			val = float64(v)
		case int64:
			val = float64(v)
		default:
			return nil, fmt.Errorf("unsupported data type in YAML: %T", v)
		}
		t.SetAt(val, i)
	}

	return t, nil
}

func convertSliceData(data any, sliceType string) (any, error) {
	// YAML decodes numeric arrays as []any, we need to convert to proper type
	if data == nil {
		return nil, fmt.Errorf("nil slice data")
	}

	anySlice, ok := data.([]any)
	if !ok {
		// Data is already the correct type
		return data, nil
	}

	// Convert based on slice type
	switch sliceType {
	case "[]float32":
		return toFloat32Slice(anySlice), nil
	case "[]float64":
		return toFloat64Slice(anySlice), nil
	case "[]int":
		return toIntSlice(anySlice), nil
	case "[]int64":
		return toInt64Slice(anySlice), nil
	case "[]int32":
		return toInt32Slice(anySlice), nil
	case "[]complex64":
		return toComplex64Slice(anySlice), nil
	default:
		return data, nil
	}
}

func toFloat32Slice(anySlice []any) []float32 {
	result := make([]float32, len(anySlice))
	for i, v := range anySlice {
		switch v := v.(type) {
		case float64:
			result[i] = float32(v)
		case int:
			result[i] = float32(v)
		}
	}
	return result
}

func toFloat64Slice(anySlice []any) []float64 {
	result := make([]float64, len(anySlice))
	for i, v := range anySlice {
		switch v := v.(type) {
		case float64:
			result[i] = v
		case int:
			result[i] = float64(v)
		}
	}
	return result
}

func toIntSlice(anySlice []any) []int {
	result := make([]int, len(anySlice))
	for i, v := range anySlice {
		switch v := v.(type) {
		case int:
			result[i] = v
		case float64:
			result[i] = int(v)
		}
	}
	return result
}

func toInt64Slice(anySlice []any) []int64 {
	result := make([]int64, len(anySlice))
	for i, v := range anySlice {
		switch v := v.(type) {
		case int64:
			result[i] = v
		case int:
			result[i] = int64(v)
		case float64:
			result[i] = int64(v)
		}
	}
	return result
}

func toInt32Slice(anySlice []any) []int32 {
	result := make([]int32, len(anySlice))
	for i, v := range anySlice {
		switch v := v.(type) {
		case int32:
			result[i] = v
		case int:
			result[i] = int32(v)
		case float64:
			result[i] = int32(v)
		}
	}
	return result
}

// toComplex64Slice reads YAML complex numbers, which are [real, imag] pairs.
func toComplex64Slice(anySlice []any) []complex64 {
	result := make([]complex64, len(anySlice))
	for i, v := range anySlice {
		if pair, ok := v.([]any); ok && len(pair) == 2 {
			var real, imag float32
			if r, ok := pair[0].(float64); ok {
				real = float32(r)
			} else if r, ok := pair[0].(int); ok {
				real = float32(r)
			}
			if im, ok := pair[1].(float64); ok {
				imag = float32(im)
			} else if im, ok := pair[1].(int); ok {
				imag = float32(im)
			}
			result[i] = complex(real, imag)
		}
	}
	return result
}
