// Im2Col, Col2Im and ScatterAdd.

package eager

import (
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Im2Col converts image patches to columns (for convolution)
// Input shape: [batch, channels, height, width]
// Output shape: [batch*outHeight*outWidth, channels*kernelH*kernelW]
// Uses fp32.Im2Col for optimized computation
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Im2Col(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Im2Col(dstOut, kernelSize, stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	tShape := t.Shape()
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.Im2Col: input must be 4D [batch, channels, height, width], got %v", tShape))
	}

	if len(kernelSize) != 2 {
		panic(fmt.Sprintf("tensor.Im2Col: kernelSize must have 2 elements [kernelH, kernelW], got %v", slices.Clone(kernelSize)))
	}
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.Im2Col: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.Im2Col: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
	}

	batchSize := tShape[0]
	channels := tShape[1]
	height := tShape[2]
	width := tShape[3]

	kernelH := kernelSize[0]
	kernelW := kernelSize[1]
	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	// Calculate output dimensions
	outHeight := (height+2*padH-kernelH)/strideH + 1
	outWidth := (width+2*padW-kernelW)/strideW + 1

	// Output shape: [batch*outHeight*outWidth, channels*kernelH*kernelW]
	colHeight := batchSize * outHeight * outWidth
	colWidth := channels * kernelH * kernelW
	outputDims := [2]int{colHeight, colWidth} // on the stack: a tensor of it is made only when there is no dst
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
			// Validate dst shape matches output shape
			if !outputShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.Im2Col: destination shape mismatch: expected %v, got %v", outputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Call fp32.Im2Col
		tData := t.float32Data()
		fp32.Im2Col(
			resultData,
			tData,
			batchSize,
			channels,
			height,
			width,
			kernelH,
			kernelW,
			padH,
			padW,
			strideH,
			strideW,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.Im2Col: unsupported data type: %T", t.Data()))
	}
}

// Col2Im converts columns back to image (inverse of Im2Col)
// Input shape: [batch*outHeight*outWidth, channels*kernelH*kernelW]
// Output shape: [batch, channels, height, width]
// Uses fp32.Col2Im for optimized computation
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Col2Im(dst types.Tensor, outputShape, kernelSize, stride, padding []int) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Col2Im(dstOut, outputShape, kernelSize, stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	colShape := t.Shape()
	if len(colShape) != 2 {
		panic(fmt.Sprintf("tensor.Col2Im: input must be 2D [batch*outHeight*outWidth, channels*kernelH*kernelW], got %v", colShape))
	}

	if len(outputShape) != 4 {
		panic(fmt.Sprintf("tensor.Col2Im: outputShape must be 4D [batch, channels, height, width], got %v", slices.Clone(outputShape)))
	}
	if len(kernelSize) != 2 {
		panic(fmt.Sprintf("tensor.Col2Im: kernelSize must have 2 elements [kernelH, kernelW], got %v", slices.Clone(kernelSize)))
	}
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.Col2Im: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.Col2Im: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
	}

	batchSize := outputShape[0]
	channels := outputShape[1]
	height := outputShape[2]
	width := outputShape[3]

	kernelH := kernelSize[0]
	kernelW := kernelSize[1]
	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	// Calculate output dimensions from input
	colHeight := colShape[0]
	outHeight := (height+2*padH-kernelH)/strideH + 1
	outWidth := (width+2*padW-kernelW)/strideW + 1

	// Validate dimensions
	if colHeight != batchSize*outHeight*outWidth {
		panic(fmt.Sprintf("tensor.Col2Im: col height %d doesn't match expected %d", colHeight, batchSize*outHeight*outWidth))
	}

	expectedDims := [4]int{batchSize, channels, height, width} // on the stack: a tensor of it is made only when there is no dst
	expectedOutputShape := shape.Shape(expectedDims[:])

	switch t.Data().(type) {
	case []float32:
		// Handle destination
		var result types.Tensor
		var resultData []float32
		if IsNil(dst) {
			result = New(t.DataType(), expectedOutputShape.Clone())
			resultData = types.GetTensorData[[]float32](result)
		} else {
			// Validate dst shape matches expected output shape
			if !expectedOutputShape.Equal(dst.Shape()) {
				panic(fmt.Sprintf("tensor.Col2Im: destination shape mismatch: expected %v, got %v", expectedOutputShape.Clone(), dst.Shape()))
			}
			result = dst
			resultData = types.GetTensorData[[]float32](dst)
		}

		// Call fp32.Col2Im (which clears the destination before accumulation)
		tData := t.float32Data()
		fp32.Col2Im(
			resultData,
			tData,
			batchSize,
			channels,
			height,
			width,
			kernelH,
			kernelW,
			padH,
			padW,
			strideH,
			strideW,
		)

		return result
	default:
		panic(fmt.Sprintf("tensor.Col2Im: unsupported data type: %T", t.Data()))
	}
}

// ScatterAdd adds values to destination tensor at positions specified by indices
// dst: destination tensor (modified in-place). The slice is cleared inside this
// helper so callers do not need to zero pooled buffers manually.
// index: indices tensor [batch, channels, outHeight, outWidth] as int32 (linear indices into dst)
// value: values to add [batch, channels, outHeight, outWidth]
// For each position in index, adds the corresponding value from value to dst[index[i]]
// This is a general scatter operation useful for gradient routing in backpropagation
func (t Tensor) ScatterAdd(dst types.Tensor, index types.Tensor, value types.Tensor) types.Tensor {
	if t.shape == nil || dst == nil || dst.Shape() == nil || index == nil || index.Shape() == nil || value == nil || value.Shape() == nil {
		return nil
	}

	tShape := t.Shape()     // Source tensor shape
	dstShape := dst.Shape() // Destination tensor shape
	indexShape := index.Shape()
	valueShape := value.Shape()

	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.ScatterAdd: source must be 4D [batch, channels, height, width], got %v", tShape))
	}
	if len(dstShape) != 4 {
		panic(fmt.Sprintf("tensor.ScatterAdd: destination must be 4D [batch, channels, inHeight, inWidth], got %v", dstShape))
	}
	if len(indexShape) != 4 {
		panic(fmt.Sprintf("tensor.ScatterAdd: index must be 4D [batch, channels, outHeight, outWidth], got %v", indexShape))
	}
	if len(valueShape) != 4 {
		panic(fmt.Sprintf("tensor.ScatterAdd: value must be 4D [batch, channels, outHeight, outWidth], got %v", valueShape))
	}

	batchSize := tShape[0]
	channels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	outHeight := indexShape[2]
	outWidth := indexShape[3]

	switch t.Data().(type) {
	case []float32:
		// The kernel walks the three buffers linearly: strided operands are read through contiguous copies, and a
		// strided destination is a scratch tensor that is copied back (clearing only the destination's own elements).
		index, value = contiguousCopy(index), contiguousCopy(value)
		target, strided := scratchFor(dst)
		dstData := types.GetTensorData[[]float32](target)
		for i := range dstData {
			dstData[i] = 0
		}
		indexDataInt32 := types.GetTensorData[[]int32](index)
		valueData := types.GetTensorData[[]float32](value)

		// Call fp32.ScatterAdd
		fp32.ScatterAdd(
			dstData,
			indexDataInt32,
			valueData,
			batchSize, channels, inHeight, inWidth,
			outHeight, outWidth,
		)

		return finishScratch(dst, target, strided)
	default:
		panic(fmt.Sprintf("tensor.ScatterAdd: unsupported data type: %T", t.Data()))
	}
}
