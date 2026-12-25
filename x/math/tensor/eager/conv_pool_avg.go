// Average pooling: forward, backward, global and adaptive.

package eager

import (
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// AvgPool2D performs average pooling operation
// Input shape: [batch, channels, height, width]
// Output shape: [batch, channels, outHeight, outWidth]
func (t Tensor) AvgPool2D(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().AvgPool2D(dstOut, kernelSize, stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.AvgPool2D: input must be 4D [batch, channels, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	channels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	kernelH := kernelSize[0]
	kernelW := kernelSize[1]
	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	outHeight := (inHeight+2*padH-kernelH)/strideH + 1
	outWidth := (inWidth+2*padW-kernelW)/strideW + 1
	// The output shape stays on the stack: a tensor of it is made only when there is no dst.
	outputDims := [4]int{batchSize, channels, outHeight, outWidth}
	outputShape := shape.Shape(outputDims[:])

	switch t.Data().(type) {
	case []float32:
		// Handle destination
		var result types.Tensor
		var resultData []float32
		if IsNil(dst) {
			result = New(t.DataType(), outputShape.Clone())
			resultData = types.GetTensorData[[]float32](result)
		} else {
			if !outputShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.AvgPool2D: destination shape mismatch: expected %v, got %v", outputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Perform average pooling using fp32
		tData := t.float32Data()
		fp32.AvgPool2D(
			resultData,
			tData,
			batchSize, channels, inHeight, inWidth,
			kernelH, kernelW, strideH, strideW, padH, padW,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.AvgPool2D: unsupported data type: %T", t.Data()))
	}
}

// AvgPool2DBackward performs backward pass for average pooling
// gradOutput: input gradient [batch, channels, outHeight, outWidth]
// kernelSize, stride, padding: pooling parameters
// Returns: gradient w.r.t. input [batch, channels, inHeight, inWidth]
func (t Tensor) AvgPool2DBackward(dst types.Tensor, gradOutput types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	if t.shape == nil || gradOutput == nil || gradOutput.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst, gradOutput) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().AvgPool2DBackward(dstOut, contiguousCopy(gradOutput), kernelSize, stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	gradOutputShape := gradOutput.Shape()

	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.AvgPool2DBackward: input must be 4D [batch, channels, height, width], got %v", tShape))
	}
	if len(gradOutputShape) != 4 {
		panic(fmt.Sprintf("tensor.AvgPool2DBackward: gradOutput must be 4D [batch, channels, outHeight, outWidth], got %v", gradOutputShape))
	}

	if len(kernelSize) != 2 {
		panic(fmt.Sprintf("tensor.AvgPool2DBackward: kernelSize must have 2 elements [kernelH, kernelW], got %v", slices.Clone(kernelSize)))
	}
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.AvgPool2DBackward: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.AvgPool2DBackward: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
	}

	batchSize := tShape[0]
	channels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	outHeight := gradOutputShape[2]
	outWidth := gradOutputShape[3]
	// The shape stays on the stack: a tensor of it is made only when there is no dst.
	expectedDims := [4]int{batchSize, channels, inHeight, inWidth}
	expectedShape := shape.Shape(expectedDims[:])

	kernelH := kernelSize[0]
	kernelW := kernelSize[1]
	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	switch t.Data().(type) {
	case []float32:
		// Handle destination
		var result types.Tensor
		var gradInputData []float32
		if IsNil(dst) {
			result = New(t.DataType(), expectedShape.Clone())
			gradInputData = types.GetTensorData[[]float32](result)
		} else {
			if !expectedShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.AvgPool2DBackward: destination shape mismatch: expected %v, got %v", expectedShape.Clone(), dst.Shape()))
			}
			result = dst
			gradInputData = types.GetTensorData[[]float32](dst)
		}

		// Get data
		gradOutputData := types.GetTensorData[[]float32](gradOutput)

		// Call fp32.AvgPool2DBackward
		fp32.AvgPool2DBackward(
			gradInputData,
			gradOutputData,
			batchSize, channels, inHeight, inWidth,
			outHeight, outWidth,
			kernelH, kernelW, strideH, strideW, padH, padW,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.AvgPool2DBackward: unsupported data type: %T", t.Data()))
	}
}

// GlobalAvgPool2D performs global average pooling
// Input shape: [batch, channels, height, width]
// Output shape: [batch, channels]
func (t Tensor) GlobalAvgPool2D(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().GlobalAvgPool2D(dstOut)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.GlobalAvgPool2D: input must be 4D [batch, channels, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	channels := tShape[1]
	height := tShape[2]
	width := tShape[3]
	outputDims := [2]int{batchSize, channels} // on the stack: a tensor of it is made only when there is no dst
	outputShape := shape.Shape(outputDims[:])

	switch t.Data().(type) {
	case []float32:
		// Handle destination
		var result types.Tensor
		var resultData []float32
		if IsNil(dst) {
			result = New(t.DataType(), outputShape.Clone())
			resultData = types.GetTensorData[[]float32](result)
		} else {
			if !outputShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.GlobalAvgPool2D: destination shape mismatch: expected %v, got %v", outputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Perform global average pooling using fp32
		tData := t.float32Data()
		fp32.GlobalAvgPool2D(
			resultData,
			tData,
			batchSize, channels, height, width,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.GlobalAvgPool2D: unsupported data type: %T", t.Data()))
	}
}

// AdaptiveAvgPool2D performs adaptive average pooling to a fixed output size
// Input shape: [batch, channels, height, width]
// outputSize: [outHeight, outWidth] - target output spatial dimensions
// Output shape: [batch, channels, outHeight, outWidth]
func (t Tensor) AdaptiveAvgPool2D(dst types.Tensor, outputSize []int) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().AdaptiveAvgPool2D(dstOut, outputSize)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.AdaptiveAvgPool2D: input must be 4D [batch, channels, height, width], got %v", tShape))
	}

	if len(outputSize) != 2 {
		panic(fmt.Sprintf("tensor.AdaptiveAvgPool2D: outputSize must have 2 elements [outHeight, outWidth], got %v", slices.Clone(outputSize)))
	}

	batchSize := tShape[0]
	channels := tShape[1]
	height := tShape[2]
	width := tShape[3]

	outHeight := outputSize[0]
	outWidth := outputSize[1]

	if outHeight <= 0 || outWidth <= 0 {
		panic(fmt.Sprintf("tensor.AdaptiveAvgPool2D: outputSize must be positive, got %v", slices.Clone(outputSize)))
	}

	outputDims := [4]int{batchSize, channels, outHeight, outWidth} // on the stack: a tensor of it is made only when there is no dst
	outputShape := shape.Shape(outputDims[:])

	switch t.Data().(type) {
	case []float32:
		// Handle destination
		var result types.Tensor
		var resultData []float32
		if IsNil(dst) {
			result = New(t.DataType(), outputShape.Clone())
			resultData = types.GetTensorData[[]float32](result)
		} else {
			if !outputShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.AdaptiveAvgPool2D: destination shape mismatch: expected %v, got %v", outputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Perform adaptive average pooling using fp32
		tData := t.float32Data()
		fp32.AdaptiveAvgPool2D(
			resultData,
			tData,
			batchSize, channels, height, width, outHeight, outWidth,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.AdaptiveAvgPool2D: unsupported data type: %T", t.Data()))
	}
}
