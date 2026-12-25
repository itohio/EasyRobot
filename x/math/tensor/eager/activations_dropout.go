// Dropout: forward, mask generation and backward.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
)

// DropoutForward applies dropout mask during forward pass: dst = t * mask.
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) DropoutForward(dst types.Tensor, mask types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if IsNil(mask) {
		return nil
	}

	if !t.Shape().Equal(mask.Shape()) {
		panic("tensor.DropoutForward: mask shape mismatch")
	}

	switch t.Data().(type) {
	case []float32:
		var tData []float32
		var dstData []float32
		var result types.Tensor
		if IsNil(dst) {
			tData = types.GetTensorData[[]float32](t)
			dstData = types.GetTensorData[[]float32](t)
			result = t
		} else {
			if !t.Shape().Equal(dst.Shape()) {
				panic("tensor.DropoutForward: destination shape mismatch")
			}
			// Copy t to dst first
			tData = types.GetTensorData[[]float32](t)
			dstData = types.GetTensorData[[]float32](dst)
			shapeSlice := t.Shape().ToSlice()
			dstStrides := dst.Strides(nil)
			tStrides := t.Strides(nil)
			types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
			result = dst
		}

		maskData := types.GetTensorData[[]float32](mask)
		tStrides := t.Strides(nil)
		dstStrides := result.Strides(nil)
		maskStrides := mask.Strides(nil)
		fp32.ElemMul(dstData, tData, maskData, []int(t.shape), dstStrides, tStrides, maskStrides)
		return result
	default:
		panic(fmt.Sprintf("tensor.DropoutForward: unsupported data type: %T", t.Data()))
	}
}

// DropoutMask generates a dropout mask tensor with the given dropout rate.
// mask[i] = 0.0 if dropped (with probability p), scale otherwise.
// scale = 1.0 / (1.0 - p) for inverted dropout.
// rng: random number generator implementing types.RNG interface
func (t Tensor) DropoutMask(p float64, scale float64, rng types.RNG) types.Tensor {
	if t.shape == nil {
		return nil
	}

	size := t.Size()
	if size == 0 {
		return t
	}

	if rng == nil {
		panic("tensor.DropoutMask: rng must not be nil")
	}

	t.FillFunc(t, func() float64 {
		if rng.Float64() < p {
			return 0.0
		} else {
			return scale
		}
	})

	return t
}

// DropoutBackward computes dropout backward pass: dst = gradOutput * mask.
// gradOutput: gradient from next layer
// mask: dropout mask used in forward pass
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) DropoutBackward(dst types.Tensor, gradOutput, mask types.Tensor) types.Tensor {
	if IsNil(gradOutput) || IsNil(mask) {
		return nil
	}

	if !gradOutput.Shape().Equal(mask.Shape()) {
		panic("tensor.DropoutBackward: gradOutput and mask shape mismatch")
	}

	var result types.Tensor
	if IsNil(dst) {
		result = gradOutput.Clone()
	} else {
		if !gradOutput.Shape().Equal(dst.Shape()) {
			panic("tensor.DropoutBackward: destination shape mismatch")
		}
		gradData := types.GetTensorData[[]float32](gradOutput)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := gradOutput.Shape().ToSlice()
		// Use Strides(nil) for read-only operations - returns stored strides directly without copy
		dstStrides := dst.Strides(nil)
		gradStrides := gradOutput.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, gradData, shapeSlice, dstStrides, gradStrides)
		result = dst
	}

	// Dropout backward: result = gradOutput * mask
	result.Multiply(nil, mask)

	return result
}
