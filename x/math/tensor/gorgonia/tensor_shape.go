// Shape operations: reshape, slice, transpose, permute, broadcast, fills and padding.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
	"gorgonia.org/tensor"
)

// Reshape returns a tensor with the same data but different shape.
func (t Tensor) Reshape(dst types.Tensor, newShape shape.Shape) types.Tensor {
	// Clone first since Reshape is in-place in gorgonia
	cloned := t.dense.Clone().(*tensor.Dense)
	err := cloned.Reshape(newShape...)
	if err != nil {
		panic(err)
	}

	result := Tensor{dense: *cloned}
	if dst != nil {
		return dst.(Tensor).Copy(result)
	}
	return result
}

// Slice extracts a contiguous slice along the specified dimension.
func (t Tensor) Slice(dst types.Tensor, dim int, start int, length int) types.Tensor {
	end := start + length
	sliced, err := t.dense.Slice(tensor.S(start, end))
	if err != nil {
		panic(err)
	}

	result := Tensor{dense: *sliced.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(result)
	}
	return result
}

// Transpose transposes dimensions.
func (t Tensor) Transpose(dst types.Tensor, dims []int) types.Tensor {
	// Clone first since T/Transpose are in-place in gorgonia
	cloned := t.dense.Clone().(*tensor.Dense)
	var err error

	if len(dims) == 0 {
		// Default: transpose last two dimensions (for 2D) or just mark as transposed
		err = cloned.T()
	} else {
		// T with axes for multi-dimensional transpose
		err = cloned.T(dims...)
	}

	if err != nil {
		panic(err)
	}

	result := Tensor{dense: *cloned}
	if dst != nil {
		return dst.(Tensor).Copy(result)
	}
	return result
}

// Permute permutes dimensions according to the provided permutation.
func (t Tensor) Permute(dst types.Tensor, dims []int) types.Tensor {
	return t.Transpose(dst, dims)
}

// BroadcastTo broadcasts the tensor to the target shape.
func (t Tensor) BroadcastTo(dst types.Tensor, shape shape.Shape) types.Tensor {
	// gorgonia doesn't have explicit broadcast, need to implement manually
	// For now, panic as not implemented
	panic("gorgonia.Tensor.BroadcastTo: not implemented")
}

// Fill fills the tensor with a constant value.
func (t Tensor) Fill(dst types.Tensor, value float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor)
	}

	// Convert value to appropriate type and fill
	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			data[i] = float32(value)
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] = value
		}
	case types.INT:
		data := target.dense.Data().([]int)
		for i := range data {
			data[i] = int(value)
		}
	case types.INT32:
		data := target.dense.Data().([]int32)
		for i := range data {
			data[i] = int32(value)
		}
	case types.INT64:
		data := target.dense.Data().([]int64)
		for i := range data {
			data[i] = int64(value)
		}
	case types.INT16:
		data := target.dense.Data().([]int16)
		for i := range data {
			data[i] = int16(value)
		}
	case types.INT8:
		data := target.dense.Data().([]int8)
		for i := range data {
			data[i] = int8(value)
		}
	default:
		panic("gorgonia.Tensor.Fill: unsupported data type")
	}

	return target
}

// FillFunc fills the tensor with values calculated by callback function.
func (t Tensor) FillFunc(dst types.Tensor, f func() float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			data[i] = float32(f())
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] = f()
		}
	default:
		panic("gorgonia.Tensor.FillFunc: unsupported data type")
	}

	return target
}

// Pad adds padding to tensor with constant value.
func (t Tensor) Pad(dst types.Tensor, padding []int, value float64) types.Tensor {
	panic("gorgonia.Tensor.Pad: not implemented")
}

// Unpad removes padding from tensor.
func (t Tensor) Unpad(dst types.Tensor, padding []int) types.Tensor {
	panic("gorgonia.Tensor.Unpad: not implemented")
}
