// Reductions: sum, mean, max, min and arg-max/min over axes, with their helpers.

package eager

import (
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	convert "github.com/itohio/EasyRobot/x/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Sum computes sum along specified dimensions.
// If no dimensions specified, sums all elements.
// Sum sums along specified dimensions. If no dimensions specified, sums all elements (matches tf.reduce_sum).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Sum(dst types.Tensor, dims []int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	result, scratch := t.reduceTensor(dst, dims, true, fp32.ReduceSum)
	if result == nil {
		return nil
	}

	if scratch {
		if IsNil(dst) {
			panic("tensor.Sum: internal scratch buffer without destination")
		}
		dstData := types.GetTensorData[[]float32](dst)
		srcData := types.GetTensorData[[]float32](result)
		shapeSlice := dst.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		srcStrides := result.Strides(nil)
		types1.CopyStridedShaped(dstData, srcData, shapeSlice, dstStrides, srcStrides)
		result.Release()
		return dst
	}

	if IsNil(dst) {
		return result
	}

	return result
}

// ReduceSum is an alias for Sum (matches TensorFlow naming: tf.reduce_sum).
func (t Tensor) ReduceSum(dst types.Tensor, dims []int) types.Tensor {
	return t.Sum(dst, dims)
}

// Mean computes mean along specified dimensions. If no dimensions specified, means all elements (matches tf.reduce_mean).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Mean(dst types.Tensor, dims []int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	result, scratch := t.reduceTensor(dst, dims, true, fp32.ReduceMean)
	if result == nil {
		return nil
	}

	if scratch {
		if IsNil(dst) {
			panic("tensor.Mean: internal scratch buffer without destination")
		}
		dstData := types.GetTensorData[[]float32](dst)
		srcData := types.GetTensorData[[]float32](result)
		shapeSlice := dst.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		srcStrides := result.Strides(nil)
		convert.CopyStridedShaped(dstData, srcData, shapeSlice, dstStrides, srcStrides)
		result.Release()
		return dst
	}

	if IsNil(dst) {
		return result
	}

	return result
}

// ReduceMean is an alias for Mean (matches TensorFlow naming: tf.reduce_mean).
func (t Tensor) ReduceMean(dst types.Tensor, dims []int) types.Tensor {
	return t.Mean(dst, dims)
}

// Max computes maximum along specified dimensions. If no dimensions specified, finds global maximum (matches tf.reduce_max).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Max(dst types.Tensor, dims []int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	result, scratch := t.reduceTensor(dst, dims, true, fp32.ReduceMax)
	if result == nil {
		return nil
	}

	if scratch {
		if IsNil(dst) {
			panic("tensor.Max: internal scratch buffer without destination")
		}
		dstData := types.GetTensorData[[]float32](dst)
		srcData := types.GetTensorData[[]float32](result)
		shapeSlice := dst.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		srcStrides := result.Strides(nil)
		convert.CopyStridedShaped(dstData, srcData, shapeSlice, dstStrides, srcStrides)
		result.Release()
		return dst
	}

	if IsNil(dst) {
		return result
	}

	return result
}

// ReduceMax is an alias for Max (matches TensorFlow naming: tf.reduce_max).
func (t Tensor) ReduceMax(dst types.Tensor, dims []int) types.Tensor {
	return t.Max(dst, dims)
}

// Min computes minimum along specified dimensions. If no dimensions specified, finds global minimum (matches tf.reduce_min).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Min(dst types.Tensor, dims []int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	result, scratch := t.reduceTensor(dst, dims, true, fp32.ReduceMin)
	if result == nil {
		return nil
	}

	if scratch {
		if IsNil(dst) {
			panic("tensor.Min: internal scratch buffer without destination")
		}
		dstData := types.GetTensorData[[]float32](dst)
		srcData := types.GetTensorData[[]float32](result)
		shapeSlice := dst.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		srcStrides := result.Strides(nil)
		convert.CopyStridedShaped(dstData, srcData, shapeSlice, dstStrides, srcStrides)
		result.Release()
		return dst
	}

	if IsNil(dst) {
		return result
	}

	return result
}

// ReduceMin is an alias for Min (matches TensorFlow naming: tf.reduce_min).
func (t Tensor) ReduceMin(dst types.Tensor, dims []int) types.Tensor {
	return t.Min(dst, dims)
}

// ArgMax returns the index of the maximum element along the specified dimension (matches tf.argmax).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) ArgMax(dst types.Tensor, dim int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	if dim < 0 || dim >= t.shape.Rank() {
		panic(fmt.Sprintf("tensor.ArgMax: dimension %d out of range for shape %v", dim, t.shape))
	}

	resultShape, axis := t.prepareArgmax(dim)
	targetShape := shape.NewShape(resultShape...)
	dtype := t.DataType()

	var target types.Tensor
	useScratch := false

	if IsNil(dst) {
		target = New(dtype, targetShape)
	} else {
		if dst.DataType() != dtype {
			panic(fmt.Sprintf("tensor.ArgMax: destination dtype mismatch: expected %v, got %v", dtype, dst.DataType()))
		}
		if !targetShape.Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.ArgMax: destination shape mismatch: expected %v, got %v", targetShape, dst.Shape()))
		}
		if dst.IsContiguous() && dst.Offset() == 0 {
			target = dst
		} else {
			tmp := New(dtype, targetShape)
			target = tmp
			useScratch = true
		}
	}

	tData := types.GetTensorData[[]float32](t)
	targetData := types.GetTensorData[[]float32](target)
	if tData == nil || targetData == nil {
		panic("tensor.ArgMax: unsupported data type")
	}

	resultStrides := target.Strides(nil)
	tStrides := t.Strides(nil)
	fp32.Argmax(
		targetData,
		target.Shape().ToSlice(),
		resultStrides,
		tData,
		t.shape.ToSlice(),
		tStrides,
		axis,
	)

	if useScratch {
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := dst.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		srcStrides := target.Strides(nil)
		convert.CopyStridedShaped(dstData, targetData, shapeSlice, dstStrides, srcStrides)
		target.Release()
		return dst
	}

	if IsNil(dst) {
		return target
	}

	return target
}

// ArgMin returns the index of the minimum element along the specified dimension (matches tf.argmin).
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) ArgMin(dst types.Tensor, dim int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	if dim < 0 || dim >= t.shape.Rank() {
		panic(fmt.Sprintf("tensor.ArgMin: dimension %d out of range for shape %v", dim, t.shape))
	}

	resultShape, axis := t.prepareArgmax(dim)
	targetShape := shape.NewShape(resultShape...)
	dtype := t.DataType()

	var target types.Tensor
	useScratch := false

	if IsNil(dst) {
		target = New(dtype, targetShape)
	} else {
		if dst.DataType() != dtype {
			panic(fmt.Sprintf("tensor.ArgMin: destination dtype mismatch: expected %v, got %v", dtype, dst.DataType()))
		}
		if !targetShape.Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.ArgMin: destination shape mismatch: expected %v, got %v", targetShape, dst.Shape()))
		}
		if dst.IsContiguous() && dst.Offset() == 0 {
			target = dst
		} else {
			tmp := New(dtype, targetShape)
			target = tmp
			useScratch = true
		}
	}

	tData := types.GetTensorData[[]float32](t)
	targetData := types.GetTensorData[[]float32](target)
	if tData == nil || targetData == nil {
		panic("tensor.ArgMin: unsupported data type")
	}

	targetStrides := target.Strides(nil)
	tStrides := t.Strides(nil)
	indices := make([]int32, target.Size())
	fp32.Argmin(
		indices,
		target.Shape().ToSlice(),
		targetStrides,
		tData,
		t.shape.ToSlice(),
		tStrides,
		axis,
	)

	for i := range indices {
		targetData[i] = float32(indices[i])
	}

	if useScratch {
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := dst.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		srcStrides := target.Strides(nil)
		convert.CopyStridedShaped(dstData, targetData, shapeSlice, dstStrides, srcStrides)
		target.Release()
		return dst
	}

	if IsNil(dst) {
		return target
	}

	return target
}

type reduceFunc func(dst []float32, dstShape []int, dstStrides []int, src []float32, srcShape []int, srcStrides []int, axes []int)

func (t Tensor) reduceTensor(dst types.Tensor, dims []int, scalarWhenEmpty bool, reducer reduceFunc) (types.Tensor, bool) {
	if t.shape == nil {
		return nil, false
	}

	axes := t.normalizeAxes(dims)
	dimSet := make(map[int]struct{}, len(axes))
	for _, axis := range axes {
		dimSet[axis] = struct{}{}
	}

	resultShape := make([]int, 0, t.shape.Rank())
	for i, d := range t.shape {
		if _, ok := dimSet[i]; !ok {
			resultShape = append(resultShape, d)
		}
	}
	if len(resultShape) == 0 && scalarWhenEmpty {
		resultShape = []int{1}
	}

	targetShape := shape.NewShape(resultShape...)
	dtype := t.DataType()

	var target types.Tensor
	useScratch := false

	if IsNil(dst) {
		target = New(dtype, targetShape)
	} else {
		if dst.DataType() != dtype {
			panic(fmt.Sprintf("tensor.reduceTensor: destination dtype mismatch: expected %v, got %v", dtype, dst.DataType()))
		}
		if !targetShape.Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.reduceTensor: destination shape mismatch: expected %v, got %v", targetShape, dst.Shape()))
		}
		if dst.IsContiguous() && dst.Offset() == 0 {
			target = dst
		} else {
			tmp := New(dtype, targetShape)
			target = tmp
			useScratch = true
		}
	}

	tData := types.GetTensorData[[]float32](t)
	targetData := types.GetTensorData[[]float32](target)
	if tData == nil || targetData == nil {
		panic("tensor.reduceTensor: unsupported data type")
	}

	var targetStridesStatic [shape.MAX_DIMS]int
	targetStrides := target.Strides(targetStridesStatic[:target.Shape().Rank()])
	var tStridesStatic [shape.MAX_DIMS]int
	tStrides := t.Strides(tStridesStatic[:t.shape.Rank()])

	reducer(
		targetData,
		target.Shape().ToSlice(),
		targetStrides,
		tData,
		t.shape.ToSlice(),
		tStrides,
		axes,
	)

	return target, useScratch
}

func (t Tensor) normalizeAxes(dims []int) []int {
	if t.shape == nil || t.shape.Rank() == 0 {
		panic("tensor: reduction on empty tensor")
	}

	if len(dims) == 0 {
		axes := make([]int, t.shape.Rank())
		for i := range axes {
			axes[i] = i
		}
		return axes
	}

	axes := append([]int(nil), dims...)
	if err := shape.Shape(t.shape).ValidateAxes(axes); err != nil {
		panic(err)
	}
	slices.Sort(axes)
	return axes
}

// prepareArgmax returns the shape of the ArgMax or ArgMin result along dim (t's shape without dim, [1] for a vector)
// and dim itself. Its callers have already returned for a nil shape and panicked for a dim outside [0, rank), so t has
// a rank of at least 1 here.
func (t Tensor) prepareArgmax(dim int) ([]int, int) {
	shape := make([]int, 0, t.shape.Rank()-1)
	for i, d := range t.shape {
		if i != dim {
			shape = append(shape, d)
		}
	}
	if len(shape) == 0 {
		shape = []int{1}
	}

	return shape, dim
}
