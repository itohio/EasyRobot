// Convolution kernel gradients: 2-D and 1-D.

package eager

import (
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// Conv2DKernelGrad computes kernel gradients for 2D convolution
// If dst is nil, creates a new kernel gradient tensor with the same shape as the kernel.
// If dst is provided, writes kernel gradient to dst and returns dst.
func (t Tensor) Conv2DKernelGrad(dst types.Tensor, outputGrad types.Tensor, kernel types.Tensor, stride, padding []int) types.Tensor {
	if t.shape == nil || outputGrad == nil || outputGrad.Shape() == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst, outputGrad, kernel) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Conv2DKernelGrad(dstOut, contiguousCopy(outputGrad), contiguousCopy(kernel), stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	outputGradShape := outputGrad.Shape()
	kernelShape := kernel.Shape()

	// Validate input shape: [batch, inChannels, height, width]
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: input must be 4D [batch, inChannels, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	inChannels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	// Validate output gradient shape: [batch, outChannels, outHeight, outWidth]
	if len(outputGradShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: outputGrad must be 4D [batch, outChannels, outHeight, outWidth], got %v", outputGradShape))
	}

	if outputGradShape[0] != batchSize {
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: outputGrad batch size %d doesn't match input batch size %d", outputGradShape[0], batchSize))
	}

	outChannels := outputGradShape[1]
	outHeight := outputGradShape[2]
	outWidth := outputGradShape[3]

	// Validate kernel shape: [outChannels, inChannels, kernelH, kernelW]
	if len(kernelShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: kernel must be 4D [outChannels, inChannels, kernelH, kernelW], got %v", kernelShape))
	}

	if kernelShape[0] != outChannels || kernelShape[1] != inChannels {
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: kernel shape %v doesn't match expected [outChannels=%d, inChannels=%d, kernelH, kernelW]", kernelShape, outChannels, inChannels))
	}

	kernelH := kernelShape[2]
	kernelW := kernelShape[3]

	// Validate stride and padding
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
	}

	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	switch t.Data().(type) {
	case []float32:
		// Handle destination
		var result types.Tensor
		var kernelGradData []float32
		if IsNil(dst) {
			// Create kernel gradient tensor
			result = New(t.DataType(), kernelShape)
			kernelGradData = types.GetTensorData[[]float32](result)
		} else {
			// Validate dst shape matches kernel shape
			if !kernelShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.Conv2DKernelGrad: destination shape mismatch: expected %v, got %v", kernelShape, dst.Shape()))
			}
			result = dst
			kernelGradData = types.GetTensorData[[]float32](dst)
		}

		// Call fp32.Conv2DKernelGrad
		tData := t.float32Data() // not GetTensorData(t): converting a Tensor to a types.Tensor copies it to the heap
		outputGradData := types.GetTensorData[[]float32](outputGrad)
		fp32.Conv2DKernelGrad(
			kernelGradData,
			tData,
			outputGradData,
			batchSize,
			inChannels,
			outChannels,
			inHeight,
			inWidth,
			outHeight,
			outWidth,
			kernelH,
			kernelW,
			strideH,
			strideW,
			padH,
			padW,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.Conv2DKernelGrad: unsupported data type: %T", t.Data()))
	}
}

// Conv1DKernelGrad computes kernel gradients for 1D convolution
// If dst is nil, creates a new kernel gradient tensor with the same shape as the kernel.
// If dst is provided, writes kernel gradient to dst and returns dst.
func (t Tensor) Conv1DKernelGrad(dst types.Tensor, outputGrad types.Tensor, kernel types.Tensor, stride, padding int) types.Tensor {
	if t.shape == nil || outputGrad == nil || outputGrad.Shape() == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst, outputGrad, kernel) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Conv1DKernelGrad(dstOut, contiguousCopy(outputGrad), contiguousCopy(kernel), stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	outputGradShape := outputGrad.Shape()
	kernelShape := kernel.Shape()

	// Handle both 2D [inChannels, length] and 3D [batch, inChannels, length] input
	var batchSize int
	var inChannels int
	var inLength int

	if len(tShape) == 2 {
		// [inChannels, length]
		inChannels = tShape[0]
		inLength = tShape[1]
		batchSize = 1
	} else if len(tShape) == 3 {
		// [batch, inChannels, length]
		batchSize = tShape[0]
		inChannels = tShape[1]
		inLength = tShape[2]
	} else {
		panic(fmt.Sprintf("tensor.Conv1DKernelGrad: input must be 2D [inChannels, length] or 3D [batch, inChannels, length], got %v", tShape))
	}

	// Handle both 2D [outChannels, length] and 3D [batch, outChannels, length] output gradient
	var outChannels int
	var outLength int

	if len(outputGradShape) == 2 {
		// [outChannels, length]
		outChannels = outputGradShape[0]
		outLength = outputGradShape[1]
		if batchSize != 1 {
			panic(fmt.Sprintf("tensor.Conv1DKernelGrad: outputGrad batch size doesn't match input"))
		}
	} else if len(outputGradShape) == 3 {
		// [batch, outChannels, length]
		if outputGradShape[0] != batchSize {
			panic(fmt.Sprintf("tensor.Conv1DKernelGrad: outputGrad batch size %d doesn't match input batch size %d", outputGradShape[0], batchSize))
		}
		outChannels = outputGradShape[1]
		outLength = outputGradShape[2]
	} else {
		panic(fmt.Sprintf("tensor.Conv1DKernelGrad: outputGrad must be 2D [outChannels, length] or 3D [batch, outChannels, length], got %v", outputGradShape))
	}

	// Validate kernel shape: [outChannels, inChannels, kernelLen]
	if len(kernelShape) != 3 {
		panic(fmt.Sprintf("tensor.Conv1DKernelGrad: kernel must be 3D [outChannels, inChannels, kernelLen], got %v", kernelShape))
	}

	if kernelShape[0] != outChannels || kernelShape[1] != inChannels {
		panic(fmt.Sprintf("tensor.Conv1DKernelGrad: kernel shape %v doesn't match expected [outChannels=%d, inChannels=%d, kernelLen]", kernelShape, outChannels, inChannels))
	}

	kernelLen := kernelShape[2]

	switch t.Data().(type) {
	case []float32:
		// Handle destination
		var result types.Tensor
		var kernelGradData []float32
		if IsNil(dst) {
			// Create kernel gradient tensor
			result = New(t.DataType(), kernelShape)
			kernelGradData = types.GetTensorData[[]float32](result)
		} else {
			// Validate dst shape matches kernel shape
			if !kernelShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.Conv1DKernelGrad: destination shape mismatch: expected %v, got %v", kernelShape, dst.Shape()))
			}
			result = dst
			kernelGradData = types.GetTensorData[[]float32](dst)
		}

		// Call fp32.Conv1DKernelGrad
		tData := t.float32Data() // not GetTensorData(t): converting a Tensor to a types.Tensor copies it to the heap
		outputGradData := types.GetTensorData[[]float32](outputGrad)
		fp32.Conv1DKernelGrad(
			kernelGradData,
			tData,
			outputGradData,
			batchSize,
			inChannels,
			outChannels,
			inLength,
			outLength,
			kernelLen,
			stride,
			padding,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.Conv1DKernelGrad: unsupported data type: %T", t.Data()))
	}
}
