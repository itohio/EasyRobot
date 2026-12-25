// Padding: Pad, PadTo, Unpad and their shared implementation.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Unpad removes padding from tensor
// padding: [padBeforeDim0, padAfterDim0, padBeforeDim1, padAfterDim1, ...]
// If dst is nil, creates a new tensor with padding removed.
// If dst is provided, copies unpadded data to dst and returns dst.
func (t Tensor) Unpad(dst types.Tensor, padding []int) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Unpad(dstOut, padding)
		return finishScratch(dst, result, dstStrided)
	}

	sh := t.Shape()
	rank := sh.Rank()
	if len(padding) != 2*rank {
		panic(fmt.Sprintf("tensor.Unpad: padding must have %d elements (2 per dimension), got %d", 2*rank, len(padding)))
	}

	// Compute unpadded shape
	newShape := make(shape.Shape, rank)
	for i := 0; i < rank; i++ {
		padBefore := padding[2*i]
		padAfter := padding[2*i+1]
		if padBefore < 0 || padAfter < 0 {
			panic(fmt.Sprintf("tensor.Unpad: padding values must be non-negative, got padBefore=%d, padAfter=%d for dim %d", padBefore, padAfter, i))
		}
		newShape[i] = sh[i] - padBefore - padAfter
		if newShape[i] <= 0 {
			panic(fmt.Sprintf("tensor.Unpad: unpadded dimension %d would be %d (invalid)", i, newShape[i]))
		}
	}

	if len(newShape) == 0 {
		if IsNil(dst) {
			result := New(t.DataType(), shape.NewShape(newShape...))
			return &result
		}
		if !newShape.Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Unpad: destination shape mismatch: expected %v, got %v", newShape, dst.Shape()))
		}
		return dst
	}

	// Handle destination
	var result types.Tensor
	var resultData []float32
	if IsNil(dst) {
		// Create new tensor
		result = New(t.DataType(), shape.NewShape(newShape...))
		resultData = types.GetTensorData[[]float32](result)
	} else {
		// Validate dst shape matches unpadded shape
		if !newShape.Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Unpad: destination shape mismatch: expected %v, got %v", newShape, dst.Shape()))
		}
		result = dst
		resultData = types.GetTensorData[[]float32](dst)
	}

	switch t.Data().(type) {
	case []float32:
		// Compute strides
		srcStrides := t.Strides(nil)
		dstStrides := shape.NewShape(newShape...).Strides(nil)

		// Calculate source offset (skip padding at the beginning of each dimension)
		srcOffset := 0
		for i := 0; i < rank; i++ {
			padBefore := padding[2*i]
			srcOffset += padBefore * srcStrides[i]
		}

		// Get data slices starting from offset
		tData := types.GetTensorData[[]float32](t)

		// Create source view starting at offset
		srcView := tData[srcOffset:]
		types1.CastClampedStridedAny(
			resultData,
			srcView,
			newShape.ToSlice(),
			dstStrides,
			srcStrides, // Use original strides (offset is handled by srcView)
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.Unpad: unsupported data type: %T", t.Data()))
	}
}

// Pad adds padding to tensor with constant value (matches tf.pad).
// padding: [padBeforeDim0, padAfterDim0, padBeforeDim1, padAfterDim1, ...]
// value: constant value to pad with
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Pad(dst types.Tensor, padding []int, value float64) types.Tensor {
	return t.pad("Pad", dst, padding, value)
}

// PadTo adds padding to tensor with constant value and stores result in dst.
// padding: [padBeforeDim0, padAfterDim0, padBeforeDim1, padAfterDim1, ...]
// value: constant value to pad with
// If dst is nil, creates a new tensor. If dst is provided, uses it (must match output shape).
func (t Tensor) PadTo(dst types.Tensor, padding []int, value float64) types.Tensor {
	return t.pad("PadTo", dst, padding, value)
}

// pad is the body of Pad and PadTo; op is the name of the method called, which begins every panic text.
func (t Tensor) pad(op string, dst types.Tensor, padding []int, value float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	sh := t.Shape()
	rank := sh.Rank()

	if len(padding) != 2*rank {
		panic(fmt.Sprintf("tensor.%s: padding must have %d elements (2 per dimension), got %d", op, 2*rank, len(padding)))
	}

	// Compute padded shape
	paddedShape := make(shape.Shape, rank)
	for i := 0; i < rank; i++ {
		padBefore := padding[2*i]
		padAfter := padding[2*i+1]
		if padBefore < 0 || padAfter < 0 {
			panic(fmt.Sprintf("tensor.%s: padding values must be non-negative, got padBefore=%d, padAfter=%d for dim %d", op, padBefore, padAfter, i))
		}
		paddedShape[i] = sh[i] + padBefore + padAfter
		if paddedShape[i] <= 0 {
			panic(fmt.Sprintf("tensor.%s: padded dimension %d would be %d (invalid)", op, i, paddedShape[i]))
		}
	}

	// Create or validate result tensor
	var result types.Tensor
	if dst == nil || dst.Empty() {
		result = New(t.DataType(), shape.NewShape(paddedShape...))
	} else {
		if !dst.Shape().Equal(shape.NewShape(paddedShape...)) {
			panic("tensor." + op + ": destination shape mismatch")
		}
		result = dst
	}

	// Fill result with padding value
	result.Fill(result, value)

	// Copy input data to the appropriate position in result
	srcStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch t.Data().(type) {
	case []float32:
		// Calculate destination offset (skip padding at the beginning of each dimension)
		dstOffset := 0
		for i := 0; i < rank; i++ {
			padBefore := padding[2*i]
			dstOffset += padBefore * dstStrides[i]
		}

		// Get data slices
		resultData := types.GetTensorData[[]float32](result)
		tData := types.GetTensorData[[]float32](t)

		// Create destination view starting at offset
		dstView := resultData[dstOffset:]

		// Copy input data to padded region
		types1.CastClampedStridedAny(
			dstView,
			tData,
			sh.ToSlice(),
			dstStrides,
			srcStrides,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.%s: unsupported data type: %T", op, t.Data()))
	}
}
