// Where: element-wise selection between two tensors by a condition.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/iter"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// Where creates a new tensor by selecting elements from a where condition is true, otherwise from b.
// condition, a, b must have compatible shapes.
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Where(dst types.Tensor, condition, a, b types.Tensor) types.Tensor {
	if t.shape == nil || condition == nil || condition.Shape() == nil || a == nil || a.Shape() == nil || b == nil || b.Shape() == nil {
		return nil
	}

	if !t.Shape().Equal(condition.Shape()) || !t.Shape().Equal(a.Shape()) || !t.Shape().Equal(b.Shape()) {
		panic("tensor.Where: shape mismatch")
	}

	var result types.Tensor
	if IsNil(dst) {
		// Create new tensor
		result = t.Clone()
		if result == nil {
			return nil
		}
	} else {
		// Validate dst shape
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Where: destination shape mismatch: expected %v, got %v", t.Shape(), dst.Shape()))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	dstStrides := result.Strides(nil)
	conditionStrides := condition.Strides(nil)
	aStrides := a.Strides(nil)
	bStrides := b.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		conditionData := types.GetTensorData[[]float32](condition)
		aData := types.GetTensorData[[]float32](a)
		bData := types.GetTensorData[[]float32](b)
		resultData := types.GetTensorData[[]float32](result)
		iter.ElemWhere[float32](
			resultData, conditionData, aData, bData,
			shape, dstStrides, conditionStrides, aStrides, bStrides,
		)
	case []float64:
		conditionData := types.GetTensorData[[]float64](condition)
		aData := types.GetTensorData[[]float64](a)
		bData := types.GetTensorData[[]float64](b)
		resultData := types.GetTensorData[[]float64](result)
		iter.ElemWhere[float64](
			resultData, conditionData, aData, bData,
			shape, dstStrides, conditionStrides, aStrides, bStrides,
		)
	case []int32:
		conditionData := types.GetTensorData[[]int32](condition)
		aData := types.GetTensorData[[]int32](a)
		bData := types.GetTensorData[[]int32](b)
		resultData := types.GetTensorData[[]int32](result)
		iter.ElemWhere[int32](
			resultData, conditionData, aData, bData,
			shape, dstStrides, conditionStrides, aStrides, bStrides,
		)
	case []int64:
		conditionData := types.GetTensorData[[]int64](condition)
		aData := types.GetTensorData[[]int64](a)
		bData := types.GetTensorData[[]int64](b)
		resultData := types.GetTensorData[[]int64](result)
		iter.ElemWhere[int64](
			resultData, conditionData, aData, bData,
			shape, dstStrides, conditionStrides, aStrides, bStrides,
		)
	case []int:
		conditionData := types.GetTensorData[[]int](condition)
		aData := types.GetTensorData[[]int](a)
		bData := types.GetTensorData[[]int](b)
		resultData := types.GetTensorData[[]int](result)
		iter.ElemWhere[int](
			resultData, conditionData, aData, bData,
			shape, dstStrides, conditionStrides, aStrides, bStrides,
		)
	case []int16:
		conditionData := types.GetTensorData[[]int16](condition)
		aData := types.GetTensorData[[]int16](a)
		bData := types.GetTensorData[[]int16](b)
		resultData := types.GetTensorData[[]int16](result)
		iter.ElemWhere[int16](
			resultData, conditionData, aData, bData,
			shape, dstStrides, conditionStrides, aStrides, bStrides,
		)
	case []int8:
		conditionData := types.GetTensorData[[]int8](condition)
		aData := types.GetTensorData[[]int8](a)
		bData := types.GetTensorData[[]int8](b)
		resultData := types.GetTensorData[[]int8](result)
		iter.ElemWhere[int8](
			resultData, conditionData, aData, bData,
			shape, dstStrides, conditionStrides, aStrides, bStrides,
		)
	default:
		panic(fmt.Sprintf("tensor.Where: unsupported data type: %T", tData))
	}
	return result
}
