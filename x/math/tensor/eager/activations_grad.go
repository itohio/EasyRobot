// Activation gradients: ReLU, sigmoid, tanh and softmax.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// ReLUGrad computes the ReLU gradient: dst[i] = gradOutput[i] * (input[i] > 0 ? 1 : 0)
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (input Tensor) ReLUGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	if input.shape == nil {
		return nil
	}
	if IsNil(gradOutput) {
		return nil
	}
	if !input.Shape().Equal(gradOutput.Shape()) {
		panic("tensor.ReLUGrad: input and gradOutput shape mismatch")
	}

	switch input.Data().(type) {
	case []float32:
		var dstData []float32
		var result types.Tensor
		if IsNil(dst) {
			result = New(gradOutput.DataType(), gradOutput.Shape())
			dstData = types.GetTensorData[[]float32](result)
		} else {
			if !gradOutput.Shape().Equal(dst.Shape()) {
				panic("tensor.ReLUGrad: destination shape mismatch")
			}
			result = dst
			dstData = types.GetTensorData[[]float32](dst)
		}

		inputData := types.GetTensorData[[]float32](input)
		gradOutputData := types.GetTensorData[[]float32](gradOutput)

		// Check if all tensors are contiguous for fast path
		shapeSlice := input.Shape().ToSlice()
		inputStrides := input.Strides(nil)
		dstStrides := result.Strides(nil)
		gradStrides := gradOutput.Strides(nil)
		if input.IsContiguous() && result.IsContiguous() && gradOutput.IsContiguous() {
			// Fast path for contiguous tensors
			size := input.Size()
			fp32.ReLUGrad(dstData, gradOutputData, inputData, size)
		} else {
			// General path with stride support
			fp32.ReLUGradStride(dstData, gradOutputData, inputData, shapeSlice, dstStrides, gradStrides, inputStrides)
		}

		return result
	default:
		panic(fmt.Sprintf("tensor.ReLUGrad: unsupported data type: %T", input.Data()))
	}
}

// SigmoidGrad computes the sigmoid gradient: dst[i] = gradOutput[i] * output[i] * (1 - output[i])
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (output Tensor) SigmoidGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	if output.shape == nil {
		return nil
	}
	if IsNil(gradOutput) {
		return nil
	}
	if !output.Shape().Equal(gradOutput.Shape()) {
		panic("tensor.SigmoidGrad: output and gradOutput shape mismatch")
	}

	switch output.Data().(type) {
	case []float32:
		var dstData []float32
		var result types.Tensor
		if IsNil(dst) {
			result = New(gradOutput.DataType(), gradOutput.Shape())
			dstData = types.GetTensorData[[]float32](result)
		} else {
			if !gradOutput.Shape().Equal(dst.Shape()) {
				panic("tensor.SigmoidGrad: destination shape mismatch")
			}
			result = dst
			dstData = types.GetTensorData[[]float32](dst)
		}

		outputData := types.GetTensorData[[]float32](output)
		gradOutputData := types.GetTensorData[[]float32](gradOutput)

		// Check if all tensors are contiguous for fast path
		shapeSlice := output.Shape().ToSlice()
		outputStrides := output.Strides(nil)
		dstStrides := result.Strides(nil)
		gradStrides := gradOutput.Strides(nil)
		if output.IsContiguous() && result.IsContiguous() && gradOutput.IsContiguous() {
			// Fast path for contiguous tensors
			size := output.Size()
			fp32.SigmoidGrad(dstData, gradOutputData, outputData, size)
		} else {
			// General path with stride support
			fp32.SigmoidGradStride(dstData, gradOutputData, outputData, shapeSlice, dstStrides, gradStrides, outputStrides)
		}

		return result
	default:
		panic(fmt.Sprintf("tensor.SigmoidGrad: unsupported data type: %T", output.Data()))
	}
}

// TanhGrad computes the tanh gradient: dst[i] = gradOutput[i] * (1 - output[i]^2)
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (output Tensor) TanhGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	if output.shape == nil {
		return nil
	}
	if IsNil(gradOutput) {
		return nil
	}
	if !output.Shape().Equal(gradOutput.Shape()) {
		panic("tensor.TanhGrad: output and gradOutput shape mismatch")
	}

	switch output.Data().(type) {
	case []float32:
		var dstData []float32
		var result types.Tensor
		if IsNil(dst) {
			result = New(gradOutput.DataType(), gradOutput.Shape())
			dstData = types.GetTensorData[[]float32](result)
		} else {
			if !gradOutput.Shape().Equal(dst.Shape()) {
				panic("tensor.TanhGrad: destination shape mismatch")
			}
			result = dst
			dstData = types.GetTensorData[[]float32](dst)
		}

		outputData := types.GetTensorData[[]float32](output)
		gradOutputData := types.GetTensorData[[]float32](gradOutput)

		// Check if all tensors are contiguous for fast path
		shapeSlice := output.Shape().ToSlice()
		outputStrides := output.Strides(nil)
		dstStrides := result.Strides(nil)
		gradStrides := gradOutput.Strides(nil)
		if output.IsContiguous() && result.IsContiguous() && gradOutput.IsContiguous() {
			// Fast path for contiguous tensors
			size := output.Size()
			fp32.TanhGrad(dstData, gradOutputData, outputData, size)
		} else {
			// General path with stride support
			fp32.TanhGradStride(dstData, gradOutputData, outputData, shapeSlice, dstStrides, gradStrides, outputStrides)
		}

		return result
	default:
		panic(fmt.Sprintf("tensor.TanhGrad: unsupported data type: %T", output.Data()))
	}
}

// SoftmaxGrad computes the softmax gradient along the specified dimension of a tensor of any rank:
// dst = output * (gradOutput - sum(gradOutput * output)), the sum over the elements along dim.
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (output Tensor) SoftmaxGrad(dst types.Tensor, gradOutput types.Tensor, dim int) types.Tensor {
	if output.shape == nil {
		return nil
	}
	if IsNil(gradOutput) {
		return nil
	}
	if !output.Shape().Equal(gradOutput.Shape()) {
		panic("tensor.SoftmaxGrad: output and gradOutput shape mismatch")
	}
	if dim < 0 || dim >= output.shape.Rank() {
		panic("tensor.SoftmaxGrad: dimension out of range")
	}

	switch output.Data().(type) {
	case []float32:
		// The kernels walk the buffers linearly: strided operands are read through contiguous copies, and a strided
		// destination is a scratch tensor that is copied back.
		var dstData []float32
		var result types.Tensor
		var strided bool
		if IsNil(dst) {
			result = New(gradOutput.DataType(), gradOutput.Shape())
			dstData = types.GetTensorData[[]float32](result)
		} else {
			if !gradOutput.Shape().Equal(dst.Shape()) {
				panic("tensor.SoftmaxGrad: destination shape mismatch")
			}
			result, strided = scratchFor(dst)
			dstData = types.GetTensorData[[]float32](result)
		}

		outputData := types.GetTensorData[[]float32](output.contiguous())
		gradOutputData := types.GetTensorData[[]float32](contiguousCopy(gradOutput))

		softmaxGradInto(dstData, gradOutputData, outputData, output.shape, dim)

		if IsNil(dst) {
			return result
		}
		return finishScratch(dst, result, strided)
	default:
		panic(fmt.Sprintf("tensor.SoftmaxGrad: unsupported data type: %T", output.Data()))
	}
}

// softmaxGradInto computes the softmax gradient along dim for contiguous buffers of the given shape: a vector by the
// dedicated kernel, other ranks by the general axis kernel (the same bits; measured, the matrix kernels are no faster).
func softmaxGradInto(dst, gradOutput, output []float32, s shape.Shape, dim int) {
	if s.Rank() == 1 {
		fp32.Softmax1DGrad(dst, gradOutput, output, s[0])
		return
	}
	outer, n, inner := softmaxLane(s, dim)
	fp32.SoftmaxAxisGrad(dst, gradOutput, output, outer, n, inner)
}
