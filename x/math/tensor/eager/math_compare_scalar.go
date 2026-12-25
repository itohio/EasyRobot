// Comparisons of a tensor with a scalar: equal, not equal, greater, less and their or-equal forms.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/iter"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// EqualScalar returns a tensor with 1.0 where t == scalar, 0.0 otherwise (matches tf.equal with scalar).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) EqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape().ToSlice()
	var tStridesStatic [shape.MAX_DIMS]int
	tStrides := t.Strides(tStridesStatic[:t.shape.Rank()])

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.EqualScalar: destination shape mismatch: expected %v, got %v", t.Shape(), dst.Shape()))
		}
		result = dst
	}
	var dstStridesStatic [shape.MAX_DIMS]int
	dstStrides := result.Strides(dstStridesStatic[:result.Shape().Rank()])

	// Type switch to support all data types
	switch t.DataType() {
	case types.FP32:
		tData := types.GetTensorData[[]float32](t)
		resultData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		iter.ElemEqualScalarStrided[float32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.FP64:
		tData := types.GetTensorData[[]float64](t)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemEqualScalarStrided[float64](
			resultData, tData, scalar,
			sh, dstStrides, tStrides,
		)
	case types.INT32:
		tData := types.GetTensorData[[]int32](t)
		resultData := types.GetTensorData[[]int32](result)
		scalar32 := int32(scalar)
		iter.ElemEqualScalarStrided[int32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.INT64:
		tData := types.GetTensorData[[]int64](t)
		resultData := types.GetTensorData[[]int64](result)
		scalar64 := int64(scalar)
		iter.ElemEqualScalarStrided[int64](
			resultData, tData, scalar64,
			sh, dstStrides, tStrides,
		)
	case types.INT:
		tData := types.GetTensorData[[]int](t)
		resultData := types.GetTensorData[[]int](result)
		scalarInt := int(scalar)
		iter.ElemEqualScalarStrided[int](
			resultData, tData, scalarInt,
			sh, dstStrides, tStrides,
		)
	case types.INT16:
		tData := types.GetTensorData[[]int16](t)
		resultData := types.GetTensorData[[]int16](result)
		scalar16 := int16(scalar)
		iter.ElemEqualScalarStrided[int16](
			resultData, tData, scalar16,
			sh, dstStrides, tStrides,
		)
	case types.INT8:
		tData := types.GetTensorData[[]int8](t)
		resultData := types.GetTensorData[[]int8](result)
		scalar8 := int8(scalar)
		iter.ElemEqualScalarStrided[int8](
			resultData, tData, scalar8,
			sh, dstStrides, tStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.EqualScalar: unsupported data type: %v", t.DataType()))
	}

	return result
}

// NotEqualScalar returns a tensor with 1.0 where t != scalar, 0.0 otherwise (matches tf.not_equal with scalar).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) NotEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape().ToSlice()
	var tStridesStatic [shape.MAX_DIMS]int
	tStrides := t.Strides(tStridesStatic[:t.shape.Rank()])

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.NotEqualScalar: destination shape mismatch: expected %v, got %v", t.Shape(), dst.Shape()))
		}
		result = dst
	}
	var dstStridesStatic [shape.MAX_DIMS]int
	dstStrides := result.Strides(dstStridesStatic[:result.Shape().Rank()])

	// Type switch to support all data types
	switch t.DataType() {
	case types.FP32:
		tData := types.GetTensorData[[]float32](t)
		resultData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		iter.ElemNotEqualScalarStrided[float32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.FP64:
		tData := types.GetTensorData[[]float64](t)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemNotEqualScalarStrided[float64](
			resultData, tData, scalar,
			sh, dstStrides, tStrides,
		)
	case types.INT32:
		tData := types.GetTensorData[[]int32](t)
		resultData := types.GetTensorData[[]int32](result)
		scalar32 := int32(scalar)
		iter.ElemNotEqualScalarStrided[int32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.INT64:
		tData := types.GetTensorData[[]int64](t)
		resultData := types.GetTensorData[[]int64](result)
		scalar64 := int64(scalar)
		iter.ElemNotEqualScalarStrided[int64](
			resultData, tData, scalar64,
			sh, dstStrides, tStrides,
		)
	case types.INT:
		tData := types.GetTensorData[[]int](t)
		resultData := types.GetTensorData[[]int](result)
		scalarInt := int(scalar)
		iter.ElemNotEqualScalarStrided[int](
			resultData, tData, scalarInt,
			sh, dstStrides, tStrides,
		)
	case types.INT16:
		tData := types.GetTensorData[[]int16](t)
		resultData := types.GetTensorData[[]int16](result)
		scalar16 := int16(scalar)
		iter.ElemNotEqualScalarStrided[int16](
			resultData, tData, scalar16,
			sh, dstStrides, tStrides,
		)
	case types.INT8:
		tData := types.GetTensorData[[]int8](t)
		resultData := types.GetTensorData[[]int8](result)
		scalar8 := int8(scalar)
		iter.ElemNotEqualScalarStrided[int8](
			resultData, tData, scalar8,
			sh, dstStrides, tStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.NotEqualScalar: unsupported data type: %v", t.DataType()))
	}

	return result
}

// GreaterScalar returns a tensor with 1.0 where t > scalar, 0.0 otherwise (matches tf.greater with scalar).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) GreaterScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape().ToSlice()
	var tStridesStatic [shape.MAX_DIMS]int
	tStrides := t.Strides(tStridesStatic[:t.shape.Rank()])

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.GreaterScalar: destination shape mismatch: expected %v, got %v", t.Shape(), dst.Shape()))
		}
		result = dst
	}
	var dstStridesStatic [shape.MAX_DIMS]int
	dstStrides := result.Strides(dstStridesStatic[:result.Shape().Rank()])

	// Type switch to support all data types
	switch t.DataType() {
	case types.FP32:
		tData := types.GetTensorData[[]float32](t)
		resultData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		iter.ElemGreaterScalarStrided[float32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.FP64:
		tData := types.GetTensorData[[]float64](t)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemGreaterScalarStrided[float64](
			resultData, tData, scalar,
			sh, dstStrides, tStrides,
		)
	case types.INT32:
		tData := types.GetTensorData[[]int32](t)
		resultData := types.GetTensorData[[]int32](result)
		scalar32 := int32(scalar)
		iter.ElemGreaterScalarStrided[int32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.INT64:
		tData := types.GetTensorData[[]int64](t)
		resultData := types.GetTensorData[[]int64](result)
		scalar64 := int64(scalar)
		iter.ElemGreaterScalarStrided[int64](
			resultData, tData, scalar64,
			sh, dstStrides, tStrides,
		)
	case types.INT:
		tData := types.GetTensorData[[]int](t)
		resultData := types.GetTensorData[[]int](result)
		scalarInt := int(scalar)
		iter.ElemGreaterScalarStrided[int](
			resultData, tData, scalarInt,
			sh, dstStrides, tStrides,
		)
	case types.INT16:
		tData := types.GetTensorData[[]int16](t)
		resultData := types.GetTensorData[[]int16](result)
		scalar16 := int16(scalar)
		iter.ElemGreaterScalarStrided[int16](
			resultData, tData, scalar16,
			sh, dstStrides, tStrides,
		)
	case types.INT8:
		tData := types.GetTensorData[[]int8](t)
		resultData := types.GetTensorData[[]int8](result)
		scalar8 := int8(scalar)
		iter.ElemGreaterScalarStrided[int8](
			resultData, tData, scalar8,
			sh, dstStrides, tStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.GreaterScalar: unsupported data type: %v", t.DataType()))
	}

	return result
}

// LessScalar returns a tensor with 1.0 where t < scalar, 0.0 otherwise (matches tf.less with scalar).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) LessScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape().ToSlice()
	var tStridesStatic [shape.MAX_DIMS]int
	tStrides := t.Strides(tStridesStatic[:t.shape.Rank()])

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.LessScalar: destination shape mismatch: expected %v, got %v", t.Shape(), dst.Shape()))
		}
		result = dst
	}
	var dstStridesStatic [shape.MAX_DIMS]int
	dstStrides := result.Strides(dstStridesStatic[:result.Shape().Rank()])

	// Type switch to support all data types
	switch t.DataType() {
	case types.FP32:
		tData := types.GetTensorData[[]float32](t)
		resultData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		iter.ElemLessScalarStrided[float32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.FP64:
		tData := types.GetTensorData[[]float64](t)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemLessScalarStrided[float64](
			resultData, tData, scalar,
			sh, dstStrides, tStrides,
		)
	case types.INT32:
		tData := types.GetTensorData[[]int32](t)
		resultData := types.GetTensorData[[]int32](result)
		scalar32 := int32(scalar)
		iter.ElemLessScalarStrided[int32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.INT64:
		tData := types.GetTensorData[[]int64](t)
		resultData := types.GetTensorData[[]int64](result)
		scalar64 := int64(scalar)
		iter.ElemLessScalarStrided[int64](
			resultData, tData, scalar64,
			sh, dstStrides, tStrides,
		)
	case types.INT:
		tData := types.GetTensorData[[]int](t)
		resultData := types.GetTensorData[[]int](result)
		scalarInt := int(scalar)
		iter.ElemLessScalarStrided[int](
			resultData, tData, scalarInt,
			sh, dstStrides, tStrides,
		)
	case types.INT16:
		tData := types.GetTensorData[[]int16](t)
		resultData := types.GetTensorData[[]int16](result)
		scalar16 := int16(scalar)
		iter.ElemLessScalarStrided[int16](
			resultData, tData, scalar16,
			sh, dstStrides, tStrides,
		)
	case types.INT8:
		tData := types.GetTensorData[[]int8](t)
		resultData := types.GetTensorData[[]int8](result)
		scalar8 := int8(scalar)
		iter.ElemLessScalarStrided[int8](
			resultData, tData, scalar8,
			sh, dstStrides, tStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.LessScalar: unsupported data type: %v", t.DataType()))
	}

	return result
}

// GreaterEqualScalar returns a tensor with 1.0 where t >= scalar, 0.0 otherwise (matches tf.greater_equal with scalar).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) GreaterEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape().ToSlice()
	var tStridesStatic [shape.MAX_DIMS]int
	tStrides := t.Strides(tStridesStatic[:t.shape.Rank()])

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.GreaterEqualScalar: destination shape mismatch: expected %v, got %v", t.Shape(), dst.Shape()))
		}
		result = dst
	}
	var dstStridesStatic [shape.MAX_DIMS]int
	dstStrides := result.Strides(dstStridesStatic[:result.Shape().Rank()])

	// Type switch to support all data types
	switch t.DataType() {
	case types.FP32:
		tData := types.GetTensorData[[]float32](t)
		resultData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		iter.ElemGreaterEqualScalarStrided[float32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.FP64:
		tData := types.GetTensorData[[]float64](t)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemGreaterEqualScalarStrided[float64](
			resultData, tData, scalar,
			sh, dstStrides, tStrides,
		)
	case types.INT32:
		tData := types.GetTensorData[[]int32](t)
		resultData := types.GetTensorData[[]int32](result)
		scalar32 := int32(scalar)
		iter.ElemGreaterEqualScalarStrided[int32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.INT64:
		tData := types.GetTensorData[[]int64](t)
		resultData := types.GetTensorData[[]int64](result)
		scalar64 := int64(scalar)
		iter.ElemGreaterEqualScalarStrided[int64](
			resultData, tData, scalar64,
			sh, dstStrides, tStrides,
		)
	case types.INT:
		tData := types.GetTensorData[[]int](t)
		resultData := types.GetTensorData[[]int](result)
		scalarInt := int(scalar)
		iter.ElemGreaterEqualScalarStrided[int](
			resultData, tData, scalarInt,
			sh, dstStrides, tStrides,
		)
	case types.INT16:
		tData := types.GetTensorData[[]int16](t)
		resultData := types.GetTensorData[[]int16](result)
		scalar16 := int16(scalar)
		iter.ElemGreaterEqualScalarStrided[int16](
			resultData, tData, scalar16,
			sh, dstStrides, tStrides,
		)
	case types.INT8:
		tData := types.GetTensorData[[]int8](t)
		resultData := types.GetTensorData[[]int8](result)
		scalar8 := int8(scalar)
		iter.ElemGreaterEqualScalarStrided[int8](
			resultData, tData, scalar8,
			sh, dstStrides, tStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.GreaterEqualScalar: unsupported data type: %v", t.DataType()))
	}

	return result
}

// LessEqualScalar returns a tensor with 1.0 where t <= scalar, 0.0 otherwise (matches tf.less_equal with scalar).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) LessEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape().ToSlice()
	var tStridesStatic [shape.MAX_DIMS]int
	tStrides := t.Strides(tStridesStatic[:t.shape.Rank()])

	var result types.Tensor
	if IsNil(dst) {
		result = New(t.DataType(), t.shape)
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.LessEqualScalar: destination shape mismatch: expected %v, got %v", t.Shape(), dst.Shape()))
		}
		result = dst
	}
	var dstStridesStatic [shape.MAX_DIMS]int
	dstStrides := result.Strides(dstStridesStatic[:result.Shape().Rank()])

	// Type switch to support all data types
	switch t.DataType() {
	case types.FP32:
		tData := types.GetTensorData[[]float32](t)
		resultData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		iter.ElemLessEqualScalarStrided[float32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.FP64:
		tData := types.GetTensorData[[]float64](t)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemLessEqualScalarStrided[float64](
			resultData, tData, scalar,
			sh, dstStrides, tStrides,
		)
	case types.INT32:
		tData := types.GetTensorData[[]int32](t)
		resultData := types.GetTensorData[[]int32](result)
		scalar32 := int32(scalar)
		iter.ElemLessEqualScalarStrided[int32](
			resultData, tData, scalar32,
			sh, dstStrides, tStrides,
		)
	case types.INT64:
		tData := types.GetTensorData[[]int64](t)
		resultData := types.GetTensorData[[]int64](result)
		scalar64 := int64(scalar)
		iter.ElemLessEqualScalarStrided[int64](
			resultData, tData, scalar64,
			sh, dstStrides, tStrides,
		)
	case types.INT:
		tData := types.GetTensorData[[]int](t)
		resultData := types.GetTensorData[[]int](result)
		scalarInt := int(scalar)
		iter.ElemLessEqualScalarStrided[int](
			resultData, tData, scalarInt,
			sh, dstStrides, tStrides,
		)
	case types.INT16:
		tData := types.GetTensorData[[]int16](t)
		resultData := types.GetTensorData[[]int16](result)
		scalar16 := int16(scalar)
		iter.ElemLessEqualScalarStrided[int16](
			resultData, tData, scalar16,
			sh, dstStrides, tStrides,
		)
	case types.INT8:
		tData := types.GetTensorData[[]int8](t)
		resultData := types.GetTensorData[[]int8](result)
		scalar8 := int8(scalar)
		iter.ElemLessEqualScalarStrided[int8](
			resultData, tData, scalar8,
			sh, dstStrides, tStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.LessEqualScalar: unsupported data type: %v", t.DataType()))
	}

	return result
}
