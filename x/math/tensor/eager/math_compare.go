// Tensor-tensor comparisons: equal, not equal, greater, less and their or-equal forms.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/iter"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// Greater creates a tensor with 1.0 where t > other, 0.0 otherwise (matches tf.greater).
// t and other must have compatible shapes.
func (t Tensor) Greater(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	if !t.Shape().Equal(other.Shape()) {
		panic("tensor.Greater: shape mismatch")
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	otherStrides := other.Strides(nil)

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Greater: destination shape mismatch")
		}
		result = dst
	}
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		resultData := types.GetTensorData[[]float32](result)
		iter.ElemGreaterThanStrided[float32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []float64:
		otherData := types.GetTensorData[[]float64](other)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemGreaterThanStrided[float64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int32:
		otherData := types.GetTensorData[[]int32](other)
		resultData := types.GetTensorData[[]int32](result)
		iter.ElemGreaterThanStrided[int32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int64:
		otherData := types.GetTensorData[[]int64](other)
		resultData := types.GetTensorData[[]int64](result)
		iter.ElemGreaterThanStrided[int64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int:
		otherData := types.GetTensorData[[]int](other)
		resultData := types.GetTensorData[[]int](result)
		iter.ElemGreaterThanStrided[int](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int16:
		otherData := types.GetTensorData[[]int16](other)
		resultData := types.GetTensorData[[]int16](result)
		iter.ElemGreaterThanStrided[int16](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int8:
		otherData := types.GetTensorData[[]int8](other)
		resultData := types.GetTensorData[[]int8](result)
		iter.ElemGreaterThanStrided[int8](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.Greater: unsupported data type: %T", tData))
	}
	return result
}

// Equal creates a tensor with 1.0 where t == other, 0.0 otherwise.
// t and other must have compatible shapes.
func (t Tensor) Equal(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	if !t.Shape().Equal(other.Shape()) {
		panic("tensor.Equal: shape mismatch")
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	otherStrides := other.Strides(nil)

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Equal: destination shape mismatch")
		}
		result = dst
	}
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		resultData := types.GetTensorData[[]float32](result)
		iter.ElemEqualStrided[float32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []float64:
		otherData := types.GetTensorData[[]float64](other)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemEqualStrided[float64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int32:
		otherData := types.GetTensorData[[]int32](other)
		resultData := types.GetTensorData[[]int32](result)
		iter.ElemEqualStrided[int32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int64:
		otherData := types.GetTensorData[[]int64](other)
		resultData := types.GetTensorData[[]int64](result)
		iter.ElemEqualStrided[int64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int:
		otherData := types.GetTensorData[[]int](other)
		resultData := types.GetTensorData[[]int](result)
		iter.ElemEqualStrided[int](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int16:
		otherData := types.GetTensorData[[]int16](other)
		resultData := types.GetTensorData[[]int16](result)
		iter.ElemEqualStrided[int16](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int8:
		otherData := types.GetTensorData[[]int8](other)
		resultData := types.GetTensorData[[]int8](result)
		iter.ElemEqualStrided[int8](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.Equal: unsupported data type: %T", tData))
	}
	return result
}

// Less creates a tensor with 1.0 where t < other, 0.0 otherwise.
// t and other must have compatible shapes.
func (t Tensor) Less(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	if !t.Shape().Equal(other.Shape()) {
		panic("tensor.Less: shape mismatch")
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	otherStrides := other.Strides(nil)

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Less: destination shape mismatch")
		}
		result = dst
	}
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		resultData := types.GetTensorData[[]float32](result)
		iter.ElemLessStrided[float32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []float64:
		otherData := types.GetTensorData[[]float64](other)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemLessStrided[float64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int32:
		otherData := types.GetTensorData[[]int32](other)
		resultData := types.GetTensorData[[]int32](result)
		iter.ElemLessStrided[int32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int64:
		otherData := types.GetTensorData[[]int64](other)
		resultData := types.GetTensorData[[]int64](result)
		iter.ElemLessStrided[int64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int:
		otherData := types.GetTensorData[[]int](other)
		resultData := types.GetTensorData[[]int](result)
		iter.ElemLessStrided[int](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int16:
		otherData := types.GetTensorData[[]int16](other)
		resultData := types.GetTensorData[[]int16](result)
		iter.ElemLessStrided[int16](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int8:
		otherData := types.GetTensorData[[]int8](other)
		resultData := types.GetTensorData[[]int8](result)
		iter.ElemLessStrided[int8](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.Less: unsupported data type: %T", tData))
	}
	return result
}

// NotEqual creates a tensor with 1.0 where t != other, 0.0 otherwise (matches tf.not_equal).
func (t Tensor) NotEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	if !t.Shape().Equal(other.Shape()) {
		panic("tensor.NotEqual: shape mismatch")
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	otherStrides := other.Strides(nil)

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.NotEqual: destination shape mismatch")
		}
		result = dst
	}
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		resultData := types.GetTensorData[[]float32](result)
		iter.ElemNotEqualStrided[float32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []float64:
		otherData := types.GetTensorData[[]float64](other)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemNotEqualStrided[float64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int32:
		otherData := types.GetTensorData[[]int32](other)
		resultData := types.GetTensorData[[]int32](result)
		iter.ElemNotEqualStrided[int32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int64:
		otherData := types.GetTensorData[[]int64](other)
		resultData := types.GetTensorData[[]int64](result)
		iter.ElemNotEqualStrided[int64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int:
		otherData := types.GetTensorData[[]int](other)
		resultData := types.GetTensorData[[]int](result)
		iter.ElemNotEqualStrided[int](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int16:
		otherData := types.GetTensorData[[]int16](other)
		resultData := types.GetTensorData[[]int16](result)
		iter.ElemNotEqualStrided[int16](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int8:
		otherData := types.GetTensorData[[]int8](other)
		resultData := types.GetTensorData[[]int8](result)
		iter.ElemNotEqualStrided[int8](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.NotEqual: unsupported data type: %T", tData))
	}
	return result
}

// GreaterEqual creates a tensor with 1.0 where t >= other, 0.0 otherwise (matches tf.greater_equal).
func (t Tensor) GreaterEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	if !t.Shape().Equal(other.Shape()) {
		panic("tensor.GreaterEqual: shape mismatch")
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	otherStrides := other.Strides(nil)

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.GreaterEqual: destination shape mismatch")
		}
		result = dst
	}
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		resultData := types.GetTensorData[[]float32](result)
		iter.ElemGreaterEqualStrided[float32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []float64:
		otherData := types.GetTensorData[[]float64](other)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemGreaterEqualStrided[float64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int32:
		otherData := types.GetTensorData[[]int32](other)
		resultData := types.GetTensorData[[]int32](result)
		iter.ElemGreaterEqualStrided[int32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int64:
		otherData := types.GetTensorData[[]int64](other)
		resultData := types.GetTensorData[[]int64](result)
		iter.ElemGreaterEqualStrided[int64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int:
		otherData := types.GetTensorData[[]int](other)
		resultData := types.GetTensorData[[]int](result)
		iter.ElemGreaterEqualStrided[int](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int16:
		otherData := types.GetTensorData[[]int16](other)
		resultData := types.GetTensorData[[]int16](result)
		iter.ElemGreaterEqualStrided[int16](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int8:
		otherData := types.GetTensorData[[]int8](other)
		resultData := types.GetTensorData[[]int8](result)
		iter.ElemGreaterEqualStrided[int8](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.GreaterEqual: unsupported data type: %T", tData))
	}
	return result
}

// LessEqual creates a tensor with 1.0 where t <= other, 0.0 otherwise (matches tf.less_equal).
func (t Tensor) LessEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	if !t.Shape().Equal(other.Shape()) {
		panic("tensor.LessEqual: shape mismatch")
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	otherStrides := other.Strides(nil)

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.LessEqual: destination shape mismatch")
		}
		result = dst
	}
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		resultData := types.GetTensorData[[]float32](result)
		iter.ElemLessEqualStrided[float32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []float64:
		otherData := types.GetTensorData[[]float64](other)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemLessEqualStrided[float64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int32:
		otherData := types.GetTensorData[[]int32](other)
		resultData := types.GetTensorData[[]int32](result)
		iter.ElemLessEqualStrided[int32](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int64:
		otherData := types.GetTensorData[[]int64](other)
		resultData := types.GetTensorData[[]int64](result)
		iter.ElemLessEqualStrided[int64](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int:
		otherData := types.GetTensorData[[]int](other)
		resultData := types.GetTensorData[[]int](result)
		iter.ElemLessEqualStrided[int](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int16:
		otherData := types.GetTensorData[[]int16](other)
		resultData := types.GetTensorData[[]int16](result)
		iter.ElemLessEqualStrided[int16](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	case []int8:
		otherData := types.GetTensorData[[]int8](other)
		resultData := types.GetTensorData[[]int8](result)
		iter.ElemLessEqualStrided[int8](
			resultData, tData, otherData,
			shape, dstStrides, tStrides, otherStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.LessEqual: unsupported data type: %T", tData))
	}
	return result
}
