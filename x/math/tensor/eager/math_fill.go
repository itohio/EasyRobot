// Constructors and fills: ZerosLike, OnesLike, FullLike, IsNil, Fill and FillFunc.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/iter"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// ZerosLike creates a new tensor with the same shape as t, filled with zeros.
func ZerosLike(t types.Tensor) types.Tensor {
	if t == nil || t.Shape() == nil {
		return nil
	}
	result := New(t.DataType(), t.Shape())
	return result
}

// OnesLike creates a new tensor with the same shape as t, filled with ones.
func OnesLike(t types.Tensor) types.Tensor {
	if t == nil || t.Shape() == nil {
		return nil
	}
	result := New(t.DataType(), t.Shape())
	// Fill with ones by scaling a zero tensor by 0 and then adding 1
	// Actually, let's use the data directly for efficiency
	resultData := types.GetTensorData[[]float32](result)
	for i := range resultData {
		resultData[i] = 1.0
	}
	return result
}

// IsNil checks whether the tensor is nil or empty.
// Returns true if t is nil, or if t.Shape() is nil, or if t.Empty() is true.
func IsNil(t types.Tensor) bool {
	if t == nil {
		return true
	}
	if t.Shape() == nil {
		return true
	}
	return t.Empty()
}

// FullLike creates a new tensor with the same shape as t, filled with the given value.
func FullLike(t types.Tensor, value float32) types.Tensor {
	if t == nil || t.Shape() == nil {
		return nil
	}
	result := New(t.DataType(), t.Shape())
	resultData := types.GetTensorData[[]float32](result)
	for i := range resultData {
		resultData[i] = value
	}
	return result
}

// Fill fills the tensor with a constant value.
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Fill(dst types.Tensor, value float64) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		dst = t
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Fill: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	switch dstData := dst.Data().(type) {
	case []float32:
		value32 := float32(value)
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemFill[float32](dstData, value32, size)
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemFillStrided[float32](dstData, value32, dst.Shape(), resultStrides)
		}
	case []float64:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemFill[float64](dstData, value, size)
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemFillStrided[float64](dstData, value, dst.Shape(), resultStrides)
		}
	case []int32:
		value32 := int32(value)
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemFill[int32](dstData, value32, size)
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemFillStrided[int32](dstData, value32, dst.Shape(), resultStrides)
		}
	case []int64:
		value64 := int64(value)
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemFill[int64](dstData, value64, size)
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemFillStrided[int64](dstData, value64, dst.Shape(), resultStrides)
		}
	case []int:
		valueInt := int(value)
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemFill[int](dstData, valueInt, size)
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemFillStrided[int](dstData, valueInt, dst.Shape(), resultStrides)
		}
	case []int16:
		value16 := int16(value)
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemFill[int16](dstData, value16, size)
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemFillStrided[int16](dstData, value16, dst.Shape(), resultStrides)
		}
	case []int8:
		value8 := int8(value)
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemFill[int8](dstData, value8, size)
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemFillStrided[int8](dstData, value8, dst.Shape(), resultStrides)
		}
	default:
		panic(fmt.Sprintf("tensor.Fill: unsupported data type: %T", dstData))
	}
	return result
}

// FillFunc sets every element to f(), converted to the element type; f is called once per element and the old values are
// ignored. If dst is nil, t is filled in place and returned; otherwise dst, which must have t's shape, is filled and
// returned. A tensor with a nil shape is returned unchanged. It panics if the shapes differ or the element type is none
// of float32, float64, int32, int64, int, int16 and int8.
func (t Tensor) FillFunc(dst types.Tensor, f func() float64) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		dst = t
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.FillFunc: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	switch dstData := dst.Data().(type) {
	case []float32:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemApplyUnary[float32](dstData, dstData, size, func(v float32) float32 {
				return float32(f())
			})
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemApplyUnaryStrided[float32](dstData, dstData, dst.Shape(), resultStrides, resultStrides, func(v float32) float32 {
				return float32(f())
			})
		}
	case []float64:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemApplyUnary[float64](dstData, dstData, size, func(v float64) float64 {
				return float64(f())
			})
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemApplyUnaryStrided[float64](dstData, dstData, dst.Shape(), resultStrides, resultStrides, func(v float64) float64 {
				return float64(f())
			})
		}
	case []int32:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemApplyUnary[int32](dstData, dstData, size, func(v int32) int32 {
				return int32(f())
			})
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemApplyUnaryStrided[int32](dstData, dstData, dst.Shape(), resultStrides, resultStrides, func(v int32) int32 {
				return int32(f())
			})
		}
	case []int64:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemApplyUnary[int64](dstData, dstData, size, func(v int64) int64 {
				return int64(f())
			})
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemApplyUnaryStrided[int64](dstData, dstData, dst.Shape(), resultStrides, resultStrides, func(v int64) int64 {
				return int64(f())
			})
		}
	case []int:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemApplyUnary[int](dstData, dstData, size, func(v int) int {
				return int(f())
			})
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemApplyUnaryStrided[int](dstData, dstData, dst.Shape(), resultStrides, resultStrides, func(v int) int {
				return int(f())
			})
		}
	case []int16:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemApplyUnary[int16](dstData, dstData, size, func(v int16) int16 {
				return int16(f())
			})
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemApplyUnaryStrided[int16](dstData, dstData, dst.Shape(), resultStrides, resultStrides, func(v int16) int16 {
				return int16(f())
			})
		}
	case []int8:
		if result.IsContiguous() {
			size := t.Size()
			iter.ElemApplyUnary[int8](dstData, dstData, size, func(v int8) int8 {
				return int8(f())
			})
		} else {
			resultStrides := result.Strides(nil)
			iter.ElemApplyUnaryStrided[int8](dstData, dstData, dst.Shape(), resultStrides, resultStrides, func(v int8) int8 {
				return int8(f())
			})
		}
	default:
		panic(fmt.Sprintf("tensor.FillFunc: unsupported data type: %T", dstData))
	}

	return result
}
