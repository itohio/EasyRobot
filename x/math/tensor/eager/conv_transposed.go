// Transposed convolutions: 2-D (with its planner) and 1-D.

package eager

import (
	"fmt"
	"slices"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Conv2DTransposed performs transposed 2D convolution (deconvolution)
// Input shape: [batch, inChannels, height, width]
// Kernel shape: [inChannels, outChannels, kernelH, kernelW] (transposed from Conv2D)
// Bias shape: [outChannels] (optional, can be nil)
// Output shape: [batch, outChannels, outHeight, outWidth]
// Uses fp32 primitive.Conv2DTransposed for optimized computation
func (t Tensor) Conv2DTransposed(dst types.Tensor, kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	if t.shape == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(dst, kernel, bias) {
		dstOut, dstStrided := scratchFor(dst)
		result := t.contiguous().Conv2DTransposed(dstOut, contiguousCopy(kernel), contiguousCopy(bias), stride, padding)
		return finishScratch(dst, result, dstStrided)
	}

	c := newConvTransposed2D(t.Shape(), kernel.Shape(), stride, padding)
	c.fitDestination(dst)

	switch t.Data().(type) {
	case []float32:
		return c.runFloat32(t, dst, kernel, bias)
	default:
		panic(fmt.Sprintf("tensor.Conv2DTransposed: unsupported data type: %T", t.Data()))
	}
}

// convTransposed2D holds the dimensions of one transposed 2D convolution: the input
// [batch, inChannels, inHeight, inWidth], the kernel [inChannels, outChannels, kernelH, kernelW],
// and the output [batch, outChannels, outHeight, outWidth], which is the base output
// (inHeight-1)*strideH - 2*padH + kernelH (and likewise wide) plus the output padding that a
// larger destination asks for.
type convTransposed2D struct {
	batchSize, inChannels, outChannels int
	inHeight, inWidth                  int
	outHeight, outWidth                int
	kernelH, kernelW                   int
	strideH, strideW                   int
	padH, padW                         int
	outputPadH, outputPadW             int
}

// newConvTransposed2D validates the input and kernel shapes, the stride and the padding, and
// returns the dimensions with the base output size and no output padding.
func newConvTransposed2D(tShape, kernelShape shape.Shape, stride, padding []int) convTransposed2D {
	// Validate input shape: [batch, inChannels, height, width]
	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: input must be 4D [batch, inChannels, height, width], got %v", tShape))
	}

	// Validate kernel shape: [inChannels, outChannels, kernelH, kernelW]
	if len(kernelShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: kernel must be 4D [inChannels, outChannels, kernelH, kernelW], got %v", kernelShape))
	}
	if kernelShape[0] != tShape[1] {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: kernel inChannels %d doesn't match input inChannels %d", kernelShape[0], tShape[1]))
	}

	// Validate stride and padding
	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: stride must have 2 elements [strideH, strideW], got %v", slices.Clone(stride)))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: padding must have 2 elements [padH, padW], got %v", slices.Clone(padding)))
	}

	c := convTransposed2D{
		batchSize:   tShape[0],
		inChannels:  tShape[1],
		outChannels: kernelShape[1],
		inHeight:    tShape[2],
		inWidth:     tShape[3],
		kernelH:     kernelShape[2],
		kernelW:     kernelShape[3],
		strideH:     stride[0],
		strideW:     stride[1],
		padH:        padding[0],
		padW:        padding[1],
	}
	c.outHeight = (c.inHeight-1)*c.strideH - 2*c.padH + c.kernelH
	c.outWidth = (c.inWidth-1)*c.strideW - 2*c.padW + c.kernelW
	return c
}

// fitDestination checks a destination's shape against the convolution and, if it is larger than
// the base output by less than a stride, takes the difference as output padding. A nil or empty
// destination leaves the base output.
func (c *convTransposed2D) fitDestination(dst types.Tensor) {
	if IsNil(dst) || dst.Shape() == nil {
		return
	}
	dstShape := dst.Shape()
	if len(dstShape) != 4 {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: destination must be 4D [batch, channels, height, width], got %v", dstShape))
	}
	if dstShape[0] != c.batchSize {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: destination batch %d doesn't match input batch %d", dstShape[0], c.batchSize))
	}
	if dstShape[1] != c.outChannels {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: destination channels %d doesn't match expected %d", dstShape[1], c.outChannels))
	}

	padHDelta := dstShape[2] - c.outHeight
	padWDelta := dstShape[3] - c.outWidth

	if padHDelta < 0 || padWDelta < 0 {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: destination spatial dims %v smaller than base output [%d %d]", dstShape[2:], c.outHeight, c.outWidth))
	}
	if padHDelta >= c.strideH || padWDelta >= c.strideW {
		panic(fmt.Sprintf("tensor.Conv2DTransposed: required output padding (%d, %d) must be less than stride (%d, %d)", padHDelta, padWDelta, c.strideH, c.strideW))
	}

	c.outputPadH = padHDelta
	c.outputPadW = padWDelta
	c.outHeight += padHDelta
	c.outWidth += padWDelta
}

// runFloat32 runs the convolution on float32 data and returns dst, or a new tensor if dst is nil.
// It works on the raw data slices; the only tensors it makes are the result and its shape.
func (c *convTransposed2D) runFloat32(t Tensor, dst, kernel, bias types.Tensor) types.Tensor {
	tData := t.float32Data() // not GetTensorData(t): converting a Tensor to a types.Tensor copies it to the heap
	kernelData := types.GetTensorData[[]float32](kernel)
	biasData, biasScalar, hasScalarBias := c.biasData(bias)

	// The expected shape stays on the stack: a tensor of it is made only when there is no dst.
	expectedDims := [4]int{c.batchSize, c.outChannels, c.outHeight, c.outWidth}
	expectedShape := shape.Shape(expectedDims[:])

	var result types.Tensor
	var resultData []float32
	if IsNil(dst) {
		result = New(t.DataType(), expectedShape.Clone())
		resultData = types.GetTensorData[[]float32](result)
	} else {
		if !dst.Shape().Equal(expectedShape) {
			panic(fmt.Sprintf("tensor.Conv2DTransposed: destination shape mismatch: expected %v, got %v", expectedShape.Clone(), dst.Shape()))
		}
		result = dst
		resultData = types.GetTensorData[[]float32](dst)
	}

	c.run(resultData, tData, kernelData, biasData)

	// A scalar bias is added to the whole output afterwards.
	if hasScalarBias && biasScalar != 0 {
		var stridesBuf [shape.MAX_DIMS]int
		outputStrides := expectedShape.Strides(stridesBuf[:len(expectedShape)])
		fp32.ElemAddScalar(resultData, resultData, biasScalar,
			expectedShape, outputStrides, outputStrides)
	}

	return result
}

// biasData returns the bias as a per-channel slice, or as a scalar (hasScalar set) to be added to
// the whole output. A nil bias gives neither.
func (c *convTransposed2D) biasData(bias types.Tensor) (data []float32, scalar float32, hasScalar bool) {
	if bias == nil || bias.Shape() == nil {
		return nil, 0, false
	}
	biasShape := bias.Shape()
	switch {
	case len(biasShape) == 1 && biasShape[0] == c.outChannels:
		data = types.GetTensorData[[]float32](bias)
	case len(biasShape) == 0:
		if raw := types.GetTensorData[[]float32](bias); len(raw) > 0 {
			scalar = raw[0]
			hasScalar = true
		}
	default:
		panic(fmt.Sprintf("tensor.Conv2DTransposed: bias must be 1D [outChannels] or scalar, got %v", biasShape))
	}
	return data, scalar, hasScalar
}

// run calls the fp32 primitive, the one with output padding only when there is some.
func (c *convTransposed2D) run(output, input, weights, bias []float32) {
	if c.outputPadH == 0 && c.outputPadW == 0 {
		fp32.Conv2DTransposed(
			output,
			input,
			weights,
			c.batchSize,
			c.inChannels,
			c.outChannels,
			c.inHeight,
			c.inWidth,
			c.outHeight,
			c.outWidth,
			c.kernelH,
			c.kernelW,
			c.strideH,
			c.strideW,
			c.padH,
			c.padW,
			bias, // nil with a scalar bias
		)
		return
	}
	fp32.Conv2DTransposedWithOutputPadding(
		output,
		input,
		weights,
		c.batchSize,
		c.inChannels,
		c.outChannels,
		c.inHeight,
		c.inWidth,
		c.outHeight,
		c.outWidth,
		c.kernelH,
		c.kernelW,
		c.strideH,
		c.strideW,
		c.padH,
		c.padW,
		c.outputPadH,
		c.outputPadW,
		bias,
	)
}

// Conv1DTransposed performs transposed 1D convolution (deconvolution)
// Input shape: [batch, inChannels, inLength]
// Kernel shape: [outChannels, inChannels, kernelLen] (forward kernel format)
// Output shape: [batch, inChannels, outLength] (note: outputs inChannels, not outChannels)
// This accepts the forward kernel format and internally transposes it
func (t Tensor) Conv1DTransposed(kernel types.Tensor, bias types.Tensor, stride, padding int) types.Tensor {
	if t.shape == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(kernel, bias) {
		result := t.contiguous().Conv1DTransposed(contiguousCopy(kernel), contiguousCopy(bias), stride, padding)
		return result
	}

	tShape := t.Shape()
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
		panic(fmt.Sprintf("tensor.Conv1DTransposed: input must be 2D [inChannels, length] or 3D [batch, inChannels, length], got %v", tShape))
	}

	// Validate kernel shape: [outChannels, inChannels, kernelLen] (forward format)
	if len(kernelShape) != 3 {
		panic(fmt.Sprintf("tensor.Conv1DTransposed: kernel must be 3D [outChannels, inChannels, kernelLen], got %v", kernelShape))
	}

	inChannelsKernel := kernelShape[1]
	if kernelShape[0] != inChannels {
		panic(fmt.Sprintf("tensor.Conv1DTransposed: kernel outChannels %d doesn't match input inChannels %d", kernelShape[0], inChannels))
	}

	kernelLen := kernelShape[2]

	// Calculate output length for transposed convolution
	// outLength = (inLength - 1) * stride - 2*padding + kernelLen
	outLength := (inLength-1)*stride - 2*padding + kernelLen

	switch t.Data().(type) {
	case []float32:
		// Extract raw data slices IMMEDIATELY - no tensor wrappers
		tData := types.GetTensorData[[]float32](t)
		kernelData := types.GetTensorData[[]float32](kernel)

		// Handle bias - extract data or prepare for scalar handling
		var biasData []float32
		var biasScalar float32
		var hasScalarBias bool
		if bias != nil && bias.Shape() != nil {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == inChannelsKernel {
				biasData = types.GetTensorData[[]float32](bias)
			} else if len(biasShape) == 0 {
				// Scalar bias - will apply after fp32 call
				biasRaw := types.GetTensorData[[]float32](bias)
				if len(biasRaw) > 0 {
					biasScalar = biasRaw[0]
					hasScalarBias = true
				}
			} else {
				panic(fmt.Sprintf("tensor.Conv1DTransposed: bias must be 1D [outChannels] or scalar, got %v", biasShape))
			}
		}

		// Calculate final output shape
		var finalShape shape.Shape
		if len(tShape) == 2 {
			finalShape = shape.NewShape(inChannelsKernel, outLength)
		} else {
			finalShape = shape.NewShape(batchSize, inChannelsKernel, outLength)
		}

		// Create ONLY the final result tensor
		result := New(t.DataType(), finalShape)
		resultData := types.GetTensorData[[]float32](result)

		// Call fp32.Conv2DTransposed DIRECTLY with 3D data treated as 4D (width=1)
		fp32.Conv2DTransposed(
			resultData, // Output: [batch, inChannelsKernel, outLength, 1] conceptually
			tData,      // Input: [batch, inChannels, inLength, 1] conceptually
			kernelData, // Kernel: [inChannels, inChannelsKernel, kernelLen, 1] conceptually
			batchSize,
			inChannels,
			inChannelsKernel, // outChannels for transposed conv
			inLength,         // inHeight
			1,                // inWidth (treating 1D as 2D with width=1)
			outLength,        // outHeight
			1,                // outWidth
			kernelLen,        // kernelH
			1,                // kernelW
			stride,           // strideH
			1,                // strideW
			padding,          // padH
			0,                // padW
			biasData,         // Can be nil if scalar bias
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
		panic(fmt.Sprintf("tensor.Conv1DTransposed: unsupported data type: %T", t.Data()))
	}
}
