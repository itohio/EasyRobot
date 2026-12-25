package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Add performs element-wise addition: dst = t + other (matches tf.add).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Add(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}
	if IsNil(other) {
		return t
	}
	if !t.Shape().Equal(other.Shape()) {
		panic(fmt.Sprintf("tensor.Add: shape mismatch: %v vs %v", t.shape, other.Shape()))
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Add: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)
	otherStrides := other.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		dstData := types.GetTensorData[[]float32](result)

		// Fast path for contiguous tensors
		if t.IsContiguous() && other.IsContiguous() && result.IsContiguous() {
			if !IsNil(dst) {
				// Copy t to dst using generics
				types1.CopyStridedShaped[float32](dstData, tData, shape, dstStrides, tStrides)
			}
			size := t.Size()
			fp32.Axpy(dstData, otherData, 1, 1, size, 1.0)
			return result
		}

		// General path
		fp32.ElemAdd(dstData, tData, otherData, shape, dstStrides, tStrides, otherStrides)
	default:
		panic(fmt.Sprintf("tensor.Add: unsupported data type: %T", tData))
	}
	return result
}

// Subtract performs element-wise subtraction: dst = t - other (matches tf.subtract).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Subtract(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}
	if IsNil(other) {
		return t
	}
	if !t.Shape().Equal(other.Shape()) {
		panic(fmt.Sprintf("tensor.Subtract: shape mismatch: %v vs %v", t.shape, other.Shape()))
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Subtract: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)
	otherStrides := other.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		dstData := types.GetTensorData[[]float32](result)

		// Fast path for contiguous tensors
		if t.IsContiguous() && other.IsContiguous() && result.IsContiguous() {
			if !IsNil(dst) {
				// Copy t to dst using generics
				types1.CopyStridedShaped(dstData, tData, shape, dstStrides, tStrides)
			}
			size := t.Size()
			fp32.Axpy(dstData, otherData, 1, 1, size, -1.0)
			return result
		}

		// General path
		fp32.ElemSub(dstData, tData, otherData, shape, dstStrides, tStrides, otherStrides)
	default:
		panic(fmt.Sprintf("tensor.Subtract: unsupported data type: %T", tData))
	}
	return result
}

// Multiply performs element-wise multiplication: dst = t * other (matches tf.multiply).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Multiply(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}
	if IsNil(other) {
		return t
	}
	if !t.Shape().Equal(other.Shape()) {
		panic(fmt.Sprintf("tensor.Multiply: shape mismatch: %v vs %v", t.shape, other.Shape()))
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Multiply: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)
	otherStrides := other.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemMul(dstData, tData, otherData, shape, dstStrides, tStrides, otherStrides)
	default:
		panic(fmt.Sprintf("tensor.Multiply: unsupported data type: %T", tData))
	}
	return result
}

// Divide performs element-wise division: dst = t / other (matches tf.divide).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Divide(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}
	if IsNil(other) {
		return t
	}
	if !t.Shape().Equal(other.Shape()) {
		panic(fmt.Sprintf("tensor.Divide: shape mismatch: %v vs %v", t.shape, other.Shape()))
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Divide: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)
	otherStrides := other.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		otherData := types.GetTensorData[[]float32](other)
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemDiv(dstData, tData, otherData, shape, dstStrides, tStrides, otherStrides)
	default:
		panic(fmt.Sprintf("tensor.Divide: unsupported data type: %T", tData))
	}
	return result
}

// ScalarMul multiplies the tensor by a scalar: dst = scalar * t (matches tf.scalar_mul).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) ScalarMul(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.ScalarMul: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)

		// Fast path for contiguous tensors (in-place only)
		if IsNil(dst) && t.IsContiguous() {
			size := t.Size()
			fp32.Scal(dstData, 1, size, scalar32)
			return result
		}

		if IsNil(dst) {
			fp32.ElemScaleInPlace(dstData, scalar32, shape, tStrides)
		} else {
			fp32.ElemScale(dstData, tData, scalar32, shape, dstStrides, tStrides)
		}
	default:
		panic(fmt.Sprintf("tensor.ScalarMul: unsupported data type: %T", tData))
	}
	return result
}

// AddScalar adds a scalar value to all elements: dst[i] = t[i] + scalar.
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) AddScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.AddScalar: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		fp32.ElemAddScalar(dstData, tData, scalar32, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.AddScalar: unsupported data type: %T", tData))
	}
	return result
}

// SubScalar subtracts a scalar value from all elements: dst[i] = t[i] - scalar.
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) SubScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.SubScalar: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		fp32.ElemSubScalar(dstData, tData, scalar32, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.SubScalar: unsupported data type: %T", tData))
	}
	return result
}

// MulScalar multiplies all elements by a scalar: dst[i] = t[i] * scalar.
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) MulScalar(dst types.Tensor, scalar float64) types.Tensor {
	return t.ScalarMul(dst, scalar)
}

// DivScalar divides all elements by a scalar: dst[i] = t[i] / scalar.
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) DivScalar(dst types.Tensor, scalar float64) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.DivScalar: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		scalar32 := float32(scalar)
		fp32.ElemDivScalar(dstData, tData, scalar32, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.DivScalar: unsupported data type: %T", tData))
	}
	return result
}

// BroadcastTo broadcasts the tensor to a new shape.
// Currently creates a view-like operation (future: implement efficient broadcasting).
func (t Tensor) BroadcastTo(dst types.Tensor, sh shape.Shape) types.Tensor {
	if t.shape == nil {
		panic("tensor.BroadcastTo: nil tensor")
	}

	targetShape := shape.NewShape(sh...)
	if len(sh) < t.shape.Rank() {
		panic(fmt.Sprintf("tensor.BroadcastTo: target shape %v has fewer dimensions than %v", sh, t.shape))
	}

	// Handle destination
	var result types.Tensor
	if IsNil(dst) {
		// If shapes match exactly, we can create a copy or use Clone semantics
		if sh.Equal(t.Shape()) {
			result = t.Clone()
			return result
		}

		// Validate broadcasting is possible
		tStrides := t.Strides(nil)
		if _, err := fp32.BroadcastStrides(t.shape.ToSlice(), tStrides, sh); err != nil {
			panic(fmt.Sprintf("tensor.BroadcastTo: %v", err))
		}

		result = New(t.DataType(), targetShape)
	} else {
		// Validate dst shape matches target shape
		if !targetShape.Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.BroadcastTo: destination shape mismatch: expected %v, got %v", targetShape, dst.Shape()))
		}

		// If shapes match exactly, copy t to dst
		if sh.Equal(t.Shape()) {
			dst.Copy(t)
			return dst
		}

		// Validate broadcasting is possible
		tStrides := t.Strides(nil)
		if _, err := fp32.BroadcastStrides(t.shape.ToSlice(), tStrides, sh); err != nil {
			panic(fmt.Sprintf("tensor.BroadcastTo: %v", err))
		}

		result = dst
	}

	switch tData := t.Data().(type) {
	case []float32:
		resultData := types.GetTensorData[[]float32](result)
		tStrides := t.Strides(nil)
		resultStrides := result.Strides(nil)
		if err := fp32.ExpandTo(
			resultData,
			tData,
			result.Shape().ToSlice(),
			t.shape.ToSlice(),
			resultStrides,
			tStrides,
		); err != nil {
			panic(fmt.Sprintf("tensor.BroadcastTo: %v", err))
		}
	default:
		panic(fmt.Sprintf("tensor.BroadcastTo: unsupported data type: %T", tData))
	}

	return result
}

// Helper functions
