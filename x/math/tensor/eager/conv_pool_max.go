// Max pooling: forward, with indices, and backward.

package eager

import (
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// MaxPool2D performs max pooling operation
// Input shape: [batch, channels, height, width]
// Output shape: [batch, channels, outHeight, outWidth]
func (t Tensor) MaxPool2D(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().MaxPool2D(dstOut, kernelSize, stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.MaxPool2D: input must be 4D [batch, channels, height, width], got %v", tShape))
	}

	if len(kernelSize) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2D: kernelSize must have 2 elements [kernelH, kernelW], got %v", slices.Clone(kernelSize)))
	}
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2D: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2D: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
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

	// Calculate output dimensions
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
				panic(fmt.Sprintf("tensor.MaxPool2D: destination shape mismatch: expected %v, got %v", outputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Perform max pooling using fp32
		tData := t.float32Data()
		fp32.MaxPool2D(
			resultData,
			tData,
			batchSize, channels, inHeight, inWidth,
			kernelH, kernelW, strideH, strideW, padH, padW,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.MaxPool2D: unsupported data type: %T", t.Data()))
	}
}

// MaxPool2DWithIndices performs max pooling and returns both output and indices
// Input shape: [batch, channels, height, width]
// Output shape: [batch, channels, outHeight, outWidth]
// Indices shape: [batch, channels, outHeight, outWidth] as int32 (linear indices into input)
// Returns: (output Tensor, indices Tensor)
func (t Tensor) MaxPool2DWithIndices(dst types.Tensor, indicesDst types.Tensor, kernelSize, stride, padding []int) (types.Tensor, types.Tensor) {
	if t.shape == nil {
		return nil, nil
	}
	if !t.IsContiguous() || !allContiguous(dst, indicesDst) {
		dstOut, dstStrided := scratchFor(dst)
		indicesDstOut, indicesDstStrided := scratchFor(indicesDst)
		r0, r1 := t.contiguous().MaxPool2DWithIndices(dstOut, indicesDstOut, kernelSize, stride, padding)
		return finishScratch(dst, r0, dstStrided), finishScratch(indicesDst, r1, indicesDstStrided)
	}

	tShape := t.Shape()
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.MaxPool2DWithIndices: input must be 4D [batch, channels, height, width], got %v", tShape))
	}

	if len(kernelSize) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2DWithIndices: kernelSize must have 2 elements [kernelH, kernelW], got %v", slices.Clone(kernelSize)))
	}
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2DWithIndices: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2DWithIndices: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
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

	// Calculate output dimensions
	outHeight := (inHeight+2*padH-kernelH)/strideH + 1
	outWidth := (inWidth+2*padW-kernelW)/strideW + 1
	// The shape stays on the stack: a tensor of it is made only when there is no dst.
	outputDims := [4]int{batchSize, channels, outHeight, outWidth}
	outputShape := shape.Shape(outputDims[:])
	indicesShape := outputShape

	switch t.Data().(type) {
	case []float32:
		// Handle destination for output
		var result types.Tensor
		var resultData []float32
		if IsNil(dst) {
			result = New(t.DataType(), outputShape.Clone())
			resultData = types.GetTensorData[[]float32](result)
		} else {
			if !outputShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.MaxPool2DWithIndices: destination shape mismatch: expected %v, got %v", outputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Handle destination for indices
		var indices types.Tensor
		var indicesDataInt32 []int32
		if IsNil(indicesDst) {
			indicesSize := batchSize * channels * outHeight * outWidth
			indicesDataInt32 = make([]int32, indicesSize)
			indices = FromArray(indicesShape.Clone(), indicesDataInt32)
		} else {
			if !indicesShape.Equal(indicesDst.Shape()) {
				panic(fmt.Sprintf("tensor.MaxPool2DWithIndices: indices destination shape mismatch: expected %v, got %v", indicesShape.Clone(), indicesDst.Shape()))
			}
			indices = indicesDst
			indicesDataInt32 = types.GetTensorData[[]int32](indicesDst)
		}

		// Perform max pooling with indices using fp32
		tData := t.float32Data()
		fp32.MaxPool2DWithIndices(
			resultData,
			tData,
			indicesDataInt32,
			batchSize, channels, inHeight, inWidth,
			kernelH, kernelW, strideH, strideW, padH, padW,
		)

		return result, indices
	default:
		panic(fmt.Sprintf("tensor.MaxPool2DWithIndices: unsupported data type: %T", t.Data()))
	}
}

// MaxPool2DBackward performs backward pass for max pooling using stored indices
// gradOutput: input gradient [batch, channels, outHeight, outWidth]
// indices: indices from forward pass [batch, channels, outHeight, outWidth] as int32
// kernelSize, stride, padding: pooling parameters
// Returns: gradient w.r.t. input [batch, channels, inHeight, inWidth]
func (t Tensor) MaxPool2DBackward(dst types.Tensor, gradOutput types.Tensor, indices types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	if t.shape == nil || gradOutput == nil || gradOutput.Shape() == nil || indices == nil || indices.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst, gradOutput, indices) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().MaxPool2DBackward(dstOut, contiguousCopy(gradOutput), contiguousCopy(indices), kernelSize, stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	gradOutputShape := gradOutput.Shape()
	indicesShape := indices.Shape()

	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.MaxPool2DBackward: input must be 4D [batch, channels, height, width], got %v", tShape))
	}
	if len(gradOutputShape) != 4 {
		panic(fmt.Sprintf("tensor.MaxPool2DBackward: gradOutput must be 4D [batch, channels, outHeight, outWidth], got %v", gradOutputShape))
	}
	if len(indicesShape) != 4 {
		panic(fmt.Sprintf("tensor.MaxPool2DBackward: indices must be 4D [batch, channels, outHeight, outWidth], got %v", indicesShape))
	}

	if len(kernelSize) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2DBackward: kernelSize must have 2 elements [kernelH, kernelW], got %v", slices.Clone(kernelSize)))
	}
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2DBackward: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.MaxPool2DBackward: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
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
				panic(fmt.Sprintf("tensor.MaxPool2DBackward: destination shape mismatch: expected %v, got %v", expectedShape.Clone(), dst.Shape()))
			}
			result = dst
			gradInputData = types.GetTensorData[[]float32](dst)
		}

		// Get data
		gradOutputData := types.GetTensorData[[]float32](gradOutput)
		indicesDataInt32 := types.GetTensorData[[]int32](indices)
		tData := t.float32Data()

		// Call fp32.MaxPool2DBackward
		fp32.MaxPool2DBackward(
			gradInputData,
			gradOutputData,
			indicesDataInt32,
			tData,
			batchSize, channels, inHeight, inWidth,
			outHeight, outWidth,
			kernelH, kernelW, strideH, strideW, padH, padW,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.MaxPool2DBackward: unsupported data type: %T", t.Data()))
	}
}
