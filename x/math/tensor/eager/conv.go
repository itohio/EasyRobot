package eager

import (
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Conv2D performs 2D convolution (matches tf.nn.conv2d).
// Input shape: [batch, inChannels, height, width]
// Kernel shape: [outChannels, inChannels, kernelH, kernelW]
// Bias shape: [outChannels] (optional, can be nil)
// Output shape: [batch, outChannels, outHeight, outWidth]
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Conv2D(dst types.Tensor, kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst, kernel, bias) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Conv2D(dstOut, contiguousCopy(kernel), contiguousCopy(bias), stride, padding)
		return finishScratch(dst, result, dstStrided)
	}
	if IsNil(kernel) {
		return nil
	}

	tShape := t.Shape()
	kernelShape := kernel.Shape()

	// Validate input shape: [batch, inChannels, height, width]
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2D: input must be 4D [batch, inChannels, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	inChannels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	// Validate kernel shape: [outChannels, inChannels, kernelH, kernelW]
	if len(kernelShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2D: kernel must be 4D [outChannels, inChannels, kernelH, kernelW], got %v", kernelShape))
	}

	if kernelShape[1] != inChannels {
		panic(fmt.Sprintf("tensor.Conv2D: kernel inChannels %d doesn't match input inChannels %d", kernelShape[1], inChannels))
	}

	outChannels := kernelShape[0]
	kernelH := kernelShape[2]
	kernelW := kernelShape[3]

	// Validate stride and padding
	if len(stride) != 2 {
		// slices.Clone: the argument of Sprintf escapes, and so would the caller's slice
		panic(fmt.Sprintf("tensor.Conv2D: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.Conv2D: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
	}

	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	// Calculate output dimensions
	outHeight := (inHeight+2*padH-kernelH)/strideH + 1
	outWidth := (inWidth+2*padW-kernelW)/strideW + 1

	switch t.Data().(type) {
	case []float32:
		// Extract raw data slices IMMEDIATELY - no tensor wrappers
		tData := t.float32Data() // not GetTensorData(t): converting a Tensor to a types.Tensor copies it to the heap
		kernelData := types.GetTensorData[[]float32](kernel)

		// Handle bias - extract data or prepare for scalar handling
		var biasData []float32
		var biasScalar float32
		var hasScalarBias bool
		if bias != nil && bias.Shape() != nil {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == outChannels {
				biasData = types.GetTensorData[[]float32](bias)
			} else if len(biasShape) == 0 {
				// Scalar bias - will apply after fp32 call
				biasRaw := types.GetTensorData[[]float32](bias)
				if len(biasRaw) > 0 {
					biasScalar = biasRaw[0]
					hasScalarBias = true
				}
			} else {
				panic(fmt.Sprintf("tensor.Conv2D: bias must be 1D [outChannels] or scalar, got %v", biasShape))
			}
		}

		// The output shape stays on the stack: a tensor of it is made only when there is no dst.
		outputDims := [4]int{batchSize, outChannels, outHeight, outWidth}
		outputShape := shape.Shape(outputDims[:])

		// Create ONLY the final result tensor (or use dst)
		var result types.Tensor
		var resultData []float32
		if IsNil(dst) {
			result = New(t.DataType(), outputShape.Clone())
			resultData = types.GetTensorData[[]float32](result)
		} else {
			if !dst.Shape().Equal(outputShape) {
				panic(fmt.Sprintf("tensor.Conv2D: destination shape mismatch: expected %v, got %v", outputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Call fp32.Conv2D DIRECTLY with raw data slices
		fp32.Conv2D(
			resultData,
			tData,
			kernelData,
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
			biasData, // Can be nil if scalar bias
		)

		// Handle scalar bias if needed - apply directly to output
		if hasScalarBias && biasScalar != 0 {
			var stridesBuf [shape.MAX_DIMS]int
			outputStrides := outputShape.Strides(stridesBuf[:len(outputShape)])
			fp32.ElemAddScalar(resultData, resultData, biasScalar,
				outputShape, outputStrides, outputStrides)
		}

		return result
	default:
		panic(fmt.Sprintf("tensor.Conv2D: unsupported data type: %T", t.Data()))
	}
}

// Conv1D performs 1D convolution (simplified 2D convolution with width=1)
// Input shape: [batch, inChannels, length] or [inChannels, length]
// Kernel shape: [outChannels, inChannels, kernelLen]
// Bias shape: [outChannels] (optional)
// Output shape: [batch, outChannels, outLen] or [outChannels, outLen]
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
// This implementation works directly with data slices - no intermediate tensor objects.
func (t Tensor) Conv1D(dst types.Tensor, kernel, bias types.Tensor, stride, padding int) types.Tensor {
	if t.shape == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst, kernel, bias) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Conv1D(dstOut, contiguousCopy(kernel), contiguousCopy(bias), stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	kernelShape := kernel.Shape()

	// Handle both 2D [inChannels, length] and 3D [batch, inChannels, length] input
	var batchSize int
	var inChannels int
	var length int

	if len(tShape) == 2 {
		// [inChannels, length]
		inChannels = tShape[0]
		length = tShape[1]
		batchSize = 1
	} else if len(tShape) == 3 {
		// [batch, inChannels, length]
		batchSize = tShape[0]
		inChannels = tShape[1]
		length = tShape[2]
	} else {
		panic(fmt.Sprintf("tensor.Conv1D: input must be 2D [inChannels, length] or 3D [batch, inChannels, length], got %v", tShape))
	}

	// Validate kernel shape: [outChannels, inChannels, kernelLen]
	if len(kernelShape) != 3 {
		panic(fmt.Sprintf("tensor.Conv1D: kernel must be 3D [outChannels, inChannels, kernelLen], got %v", kernelShape))
	}

	if kernelShape[1] != inChannels {
		panic(fmt.Sprintf("tensor.Conv1D: kernel inChannels %d doesn't match input inChannels %d", kernelShape[1], inChannels))
	}

	outChannels := kernelShape[0]
	kernelLen := kernelShape[2]

	// Calculate output length
	outLen := (length+2*padding-kernelLen)/stride + 1

	switch t.Data().(type) {
	case []float32:
		// Extract raw data slices IMMEDIATELY - no tensor wrappers
		tData := t.float32Data() // not GetTensorData(t): converting a Tensor to a types.Tensor copies it to the heap
		kernelData := types.GetTensorData[[]float32](kernel)

		// Handle bias - extract data or prepare for scalar handling
		var biasData []float32
		var biasScalar float32
		var hasScalarBias bool
		if bias != nil && bias.Shape() != nil {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == outChannels {
				biasData = types.GetTensorData[[]float32](bias)
			} else if len(biasShape) == 0 {
				// Scalar bias - will apply after fp32 call
				biasRaw := types.GetTensorData[[]float32](bias)
				if len(biasRaw) > 0 {
					biasScalar = biasRaw[0]
					hasScalarBias = true
				}
			} else {
				panic(fmt.Sprintf("tensor.Conv1D: bias must be 1D [outChannels] or scalar, got %v", biasShape))
			}
		}

		// Calculate final output shape, on the stack: a tensor of it is made only when there is no dst.
		var finalDims [3]int
		var finalShape shape.Shape
		if len(tShape) == 2 {
			finalDims = [3]int{outChannels, outLen}
			finalShape = finalDims[:2]
		} else {
			finalDims = [3]int{batchSize, outChannels, outLen}
			finalShape = finalDims[:]
		}

		// Create ONLY the final result tensor (or use dst)
		var result types.Tensor
		var resultData []float32
		if IsNil(dst) {
			result = New(t.DataType(), finalShape.Clone())
			resultData = types.GetTensorData[[]float32](result)
		} else {
			if !dst.Shape().Equal(finalShape) {
				panic(fmt.Sprintf("tensor.Conv1D: destination shape mismatch: expected %v, got %v", finalShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Call fp32.Conv2D DIRECTLY with 3D data treated as 4D (width=1)
		fp32.Conv2D(
			resultData, // Output: [batch, outChannels, outLen, 1] conceptually
			tData,      // Input: [batch, inChannels, length, 1] conceptually
			kernelData, // Kernel: [outChannels, inChannels, kernelLen, 1] conceptually
			batchSize,
			inChannels,
			outChannels,
			length,    // inHeight
			1,         // inWidth (treating 1D as 2D with width=1)
			outLen,    // outHeight
			1,         // outWidth
			kernelLen, // kernelH
			1,         // kernelW
			stride,    // strideH
			1,         // strideW
			padding,   // padH
			0,         // padW
			biasData,  // Can be nil if scalar bias
		)

		// Handle scalar bias if needed - apply directly to output
		if hasScalarBias && biasScalar != 0 {
			var stridesBuf [shape.MAX_DIMS]int
			outputStrides := finalShape.Strides(stridesBuf[:len(finalShape)])
			fp32.ElemAddScalar(resultData, resultData, biasScalar,
				finalShape, outputStrides, outputStrides)
		}

		return result
	default:
		panic(fmt.Sprintf("tensor.Conv1D: unsupported data type: %T", t.Data()))
	}
}
