// Convolution, im2col and pooling.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// Conv1D performs 1D convolution.
// Falls back to eager_tensor implementation for now.
func (t Tensor) Conv1D(dst types.Tensor, kernel, bias types.Tensor, stride, padding int) types.Tensor {
	// Convert to eager tensor, perform operation, convert back
	eagerInput := t.ToEagerTensor()
	eagerKernel := convertToEager(kernel)
	var eagerBias types.Tensor
	if bias != nil && bias.Size() > 0 {
		eagerBias = convertToEager(bias)
	}

	eagerResult := eagerInput.Conv1D(nil, eagerKernel, eagerBias, stride, padding)
	return FromEagerTensor(eagerResult)
}

// Conv2D performs 2D convolution.
// Falls back to eager_tensor implementation for now.
func (t Tensor) Conv2D(dst types.Tensor, kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	// Convert to eager tensor, perform operation, convert back
	eagerInput := t.ToEagerTensor()
	eagerKernel := convertToEager(kernel)
	var eagerBias types.Tensor
	if bias != nil && bias.Size() > 0 {
		eagerBias = convertToEager(bias)
	}

	eagerResult := eagerInput.Conv2D(nil, eagerKernel, eagerBias, stride, padding)
	return FromEagerTensor(eagerResult)
}

// Conv2DTransposed performs transposed 2D convolution.
// Falls back to eager_tensor implementation.
func (t Tensor) Conv2DTransposed(dst types.Tensor, kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerKernel := convertToEager(kernel)
	var eagerBias types.Tensor
	if bias != nil && bias.Size() > 0 {
		eagerBias = convertToEager(bias)
	}

	eagerResult := eagerInput.Conv2DTransposed(nil, eagerKernel, eagerBias, stride, padding)
	return FromEagerTensor(eagerResult)
}

// Conv2DKernelGrad computes the gradient of the convolution kernel.
func (t Tensor) Conv2DKernelGrad(dst types.Tensor, outputGrad, kernel types.Tensor, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerOutputGrad := convertToEager(outputGrad)
	eagerKernel := convertToEager(kernel)

	eagerResult := eagerInput.Conv2DKernelGrad(nil, eagerOutputGrad, eagerKernel, stride, padding)
	return FromEagerTensor(eagerResult)
}

// Conv1DKernelGrad computes the gradient of the 1D convolution kernel.
func (t Tensor) Conv1DKernelGrad(dst types.Tensor, outputGrad, kernel types.Tensor, stride, padding int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerOutputGrad := convertToEager(outputGrad)
	eagerKernel := convertToEager(kernel)

	eagerResult := eagerInput.Conv1DKernelGrad(nil, eagerOutputGrad, eagerKernel, stride, padding)
	return FromEagerTensor(eagerResult)
}

// Im2Col converts image patches to columns.
func (t Tensor) Im2Col(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerResult := eagerInput.Im2Col(nil, kernelSize, stride, padding)
	return FromEagerTensor(eagerResult)
}

// Col2Im converts columns back to image.
func (t Tensor) Col2Im(dst types.Tensor, outputShape, kernelSize, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerResult := eagerInput.Col2Im(nil, outputShape, kernelSize, stride, padding)
	return FromEagerTensor(eagerResult)
}

// MaxPool2D performs max pooling operation.
func (t Tensor) MaxPool2D(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerResult := eagerInput.MaxPool2D(nil, kernelSize, stride, padding)
	return FromEagerTensor(eagerResult)
}

// MaxPool2DWithIndices performs max pooling and returns both output and indices.
func (t Tensor) MaxPool2DWithIndices(dst types.Tensor, indicesDst types.Tensor, kernelSize, stride, padding []int) (types.Tensor, types.Tensor) {
	eagerInput := t.ToEagerTensor()
	eagerOut, eagerIndices := eagerInput.MaxPool2DWithIndices(nil, nil, kernelSize, stride, padding)
	return FromEagerTensor(eagerOut), FromEagerTensor(eagerIndices)
}

// MaxPool2DBackward performs backward pass for max pooling.
func (t Tensor) MaxPool2DBackward(dst types.Tensor, gradOutput, indices types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerGradOutput := convertToEager(gradOutput)
	eagerIndices := convertToEager(indices)
	eagerResult := eagerInput.MaxPool2DBackward(nil, eagerGradOutput, eagerIndices, kernelSize, stride, padding)
	return FromEagerTensor(eagerResult)
}

// AvgPool2D performs average pooling operation.
func (t Tensor) AvgPool2D(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerResult := eagerInput.AvgPool2D(nil, kernelSize, stride, padding)
	return FromEagerTensor(eagerResult)
}

// AvgPool2DBackward performs backward pass for average pooling.
func (t Tensor) AvgPool2DBackward(dst types.Tensor, gradOutput types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerGradOutput := convertToEager(gradOutput)
	eagerResult := eagerInput.AvgPool2DBackward(nil, eagerGradOutput, kernelSize, stride, padding)
	return FromEagerTensor(eagerResult)
}

// GlobalAvgPool2D performs global average pooling.
func (t Tensor) GlobalAvgPool2D(dst types.Tensor) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerResult := eagerInput.GlobalAvgPool2D(nil)
	return FromEagerTensor(eagerResult)
}

// AdaptiveAvgPool2D performs adaptive average pooling to fixed output size.
func (t Tensor) AdaptiveAvgPool2D(dst types.Tensor, outputSize []int) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerResult := eagerInput.AdaptiveAvgPool2D(nil, outputSize)
	return FromEagerTensor(eagerResult)
}
