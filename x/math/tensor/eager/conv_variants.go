// Convolution variants: depthwise, grouped, dilated and 3-D.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// DepthwiseConv2D performs depthwise separable 2D convolution
// Input shape: [batch, inChannels, height, width]
// Kernel shape: [inChannels, 1, kernelH, kernelW] or [inChannels, kernelH, kernelW]
// Bias shape: [inChannels] (optional, can be nil)
// Output shape: [batch, inChannels, outHeight, outWidth]
// Each input channel is convolved with its own kernel (depth multiplier = 1)
func (t Tensor) DepthwiseConv2D(kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	if t.shape == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(kernel, bias) {
		result := t.contiguous().DepthwiseConv2D(contiguousCopy(kernel), contiguousCopy(bias), stride, padding)
		return result
	}

	tShape := t.Shape()
	kernelShape := kernel.Shape()

	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.DepthwiseConv2D: input must be 4D [batch, inChannels, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	inChannels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	// Kernel shape can be [inChannels, 1, kernelH, kernelW] or [inChannels, kernelH, kernelW]
	var kernelH, kernelW int
	if len(kernelShape) == 4 {
		if kernelShape[0] != inChannels || kernelShape[1] != 1 {
			panic(fmt.Sprintf("tensor.DepthwiseConv2D: kernel must be [inChannels, 1, kernelH, kernelW], got %v", kernelShape))
		}
		kernelH = kernelShape[2]
		kernelW = kernelShape[3]
	} else if len(kernelShape) == 3 {
		if kernelShape[0] != inChannels {
			panic(fmt.Sprintf("tensor.DepthwiseConv2D: kernel must be [inChannels, kernelH, kernelW], got %v", kernelShape))
		}
		kernelH = kernelShape[1]
		kernelW = kernelShape[2]
	} else {
		panic(fmt.Sprintf("tensor.DepthwiseConv2D: kernel must be 3D or 4D, got %v", kernelShape))
	}

	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.DepthwiseConv2D: stride must have 2 elements [strideH, strideW], got %v", stride))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.DepthwiseConv2D: padding must have 2 elements [padH, padW], got %v", padding))
	}

	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	outHeight := (inHeight+2*padH-kernelH)/strideH + 1
	outWidth := (inWidth+2*padW-kernelW)/strideW + 1

	switch t.Data().(type) {
	case []float32:
		var biasData []float32
		if bias != nil && bias.Shape() != nil {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == inChannels {
				biasData = types.GetTensorData[[]float32](bias)
			} else {
				panic(fmt.Sprintf("tensor.DepthwiseConv2D: bias must be 1D [inChannels], got %v", biasShape))
			}
		}

		result := New(t.DataType(), shape.NewShape(batchSize, inChannels, outHeight, outWidth))
		resultPtr := &result

		// Convert kernel to 3D format [channels, kernelH, kernelW] for fp32 function
		kernelData := types.GetTensorData[[]float32](kernel)
		if len(kernelShape) == 4 {
			// Convert from [channels, 1, kernelH, kernelW] to [channels, kernelH, kernelW]
			kernel3D := make([]float32, inChannels*kernelH*kernelW)
			for c := 0; c < inChannels; c++ {
				dstOffset := c * kernelH * kernelW
				copy(kernel3D[dstOffset:dstOffset+kernelH*kernelW], kernelData[dstOffset:dstOffset+kernelH*kernelW])
			}
			kernelData = kernel3D
		}

		// Perform depthwise convolution using fp32
		resultData := types.GetTensorData[[]float32](resultPtr)
		tData := types.GetTensorData[[]float32](t)
		fp32.DepthwiseConv2D(
			resultData,
			tData,
			kernelData,
			biasData,
			batchSize, inChannels, inHeight, inWidth,
			kernelH, kernelW, strideH, strideW, padH, padW,
		)

		return resultPtr
	default:
		panic(fmt.Sprintf("tensor.DepthwiseConv2D: unsupported data type: %T", t.Data()))
	}
}

// GroupConv2D performs grouped 2D convolution
// Input shape: [batch, inChannels, height, width]
// Kernel shape: [outChannels, inChannels/groups, kernelH, kernelW]
// Bias shape: [outChannels] (optional, can be nil)
// groups: number of groups (inChannels must be divisible by groups)
// Output shape: [batch, outChannels, outHeight, outWidth]
func (t Tensor) GroupConv2D(kernel, bias types.Tensor, stride, padding []int, groups int) types.Tensor {
	if t.shape == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(kernel, bias) {
		result := t.contiguous().GroupConv2D(contiguousCopy(kernel), contiguousCopy(bias), stride, padding, groups)
		return result
	}

	tShape := t.Shape()
	kernelShape := kernel.Shape()

	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.GroupConv2D: input must be 4D [batch, inChannels, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	inChannels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	if inChannels%groups != 0 {
		panic(fmt.Sprintf("tensor.GroupConv2D: inChannels %d must be divisible by groups %d", inChannels, groups))
	}

	channelsPerGroup := inChannels / groups

	if len(kernelShape) != 4 {
		panic(fmt.Sprintf("tensor.GroupConv2D: kernel must be 4D [outChannels, inChannels/groups, kernelH, kernelW], got %v", kernelShape))
	}

	outChannels := kernelShape[0]
	if kernelShape[1] != channelsPerGroup {
		panic(fmt.Sprintf("tensor.GroupConv2D: kernel inChannels/groups %d doesn't match expected %d", kernelShape[1], channelsPerGroup))
	}

	if outChannels%groups != 0 {
		panic(fmt.Sprintf("tensor.GroupConv2D: outChannels %d must be divisible by groups %d", outChannels, groups))
	}

	kernelH := kernelShape[2]
	kernelW := kernelShape[3]

	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.GroupConv2D: stride must have 2 elements [strideH, strideW], got %v", stride))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.GroupConv2D: padding must have 2 elements [padH, padW], got %v", padding))
	}

	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]

	outHeight := (inHeight+2*padH-kernelH)/strideH + 1
	outWidth := (inWidth+2*padW-kernelW)/strideW + 1

	switch t.Data().(type) {
	case []float32:
		var biasData []float32
		if bias != nil && bias.Shape() != nil {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == outChannels {
				biasData = types.GetTensorData[[]float32](bias)
			} else {
				panic(fmt.Sprintf("tensor.GroupConv2D: bias must be 1D [outChannels], got %v", biasShape))
			}
		}

		result := New(t.DataType(), shape.NewShape(batchSize, outChannels, outHeight, outWidth))
		resultPtr := &result

		// Perform grouped convolution using fp32
		resultData := types.GetTensorData[[]float32](resultPtr)
		tData := types.GetTensorData[[]float32](t)
		kernelData := types.GetTensorData[[]float32](kernel)
		fp32.GroupConv2D(
			resultData,
			tData,
			kernelData,
			biasData,
			batchSize, inChannels, outChannels, inHeight, inWidth,
			kernelH, kernelW, strideH, strideW, padH, padW, groups,
		)

		return resultPtr
	default:
		panic(fmt.Sprintf("tensor.GroupConv2D: unsupported data type: %T", t.Data()))
	}
}

// DilatedConv2D performs dilated (atrous) 2D convolution
// Input shape: [batch, inChannels, height, width]
// Kernel shape: [outChannels, inChannels, kernelH, kernelW]
// Bias shape: [outChannels] (optional, can be nil)
// dilation: [dilationH, dilationW] - dilation rates
// Output shape: [batch, outChannels, outHeight, outWidth]
func (t Tensor) DilatedConv2D(kernel, bias types.Tensor, stride, padding, dilation []int) types.Tensor {
	if t.shape == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(kernel, bias) {
		result := t.contiguous().DilatedConv2D(contiguousCopy(kernel), contiguousCopy(bias), stride, padding, dilation)
		return result
	}

	tShape := t.Shape()
	kernelShape := kernel.Shape()

	if len(tShape) != 4 {
		panic(fmt.Sprintf("tensor.DilatedConv2D: input must be 4D [batch, inChannels, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	inChannels := tShape[1]
	inHeight := tShape[2]
	inWidth := tShape[3]

	if len(kernelShape) != 4 {
		panic(fmt.Sprintf("tensor.DilatedConv2D: kernel must be 4D [outChannels, inChannels, kernelH, kernelW], got %v", kernelShape))
	}

	if kernelShape[1] != inChannels {
		panic(fmt.Sprintf("tensor.DilatedConv2D: kernel inChannels %d doesn't match input inChannels %d", kernelShape[1], inChannels))
	}

	outChannels := kernelShape[0]
	kernelH := kernelShape[2]
	kernelW := kernelShape[3]

	if len(stride) != 2 {
		panic(fmt.Sprintf("tensor.DilatedConv2D: stride must have 2 elements [strideH, strideW], got %v", stride))
	}
	if len(padding) != 2 {
		panic(fmt.Sprintf("tensor.DilatedConv2D: padding must have 2 elements [padH, padW], got %v", padding))
	}
	if len(dilation) != 2 {
		panic(fmt.Sprintf("tensor.DilatedConv2D: dilation must have 2 elements [dilationH, dilationW], got %v", dilation))
	}

	strideH := stride[0]
	strideW := stride[1]
	padH := padding[0]
	padW := padding[1]
	dilationH := dilation[0]
	dilationW := dilation[1]

	// Calculate effective kernel size with dilation
	effKernelH := (kernelH-1)*dilationH + 1
	effKernelW := (kernelW-1)*dilationW + 1

	outHeight := (inHeight+2*padH-effKernelH)/strideH + 1
	outWidth := (inWidth+2*padW-effKernelW)/strideW + 1

	switch t.Data().(type) {
	case []float32:
		var biasData []float32
		if bias != nil && bias.Shape() != nil {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == outChannels {
				biasData = types.GetTensorData[[]float32](bias)
			} else {
				panic(fmt.Sprintf("tensor.DilatedConv2D: bias must be 1D [outChannels], got %v", biasShape))
			}
		}

		result := New(t.DataType(), shape.NewShape(batchSize, outChannels, outHeight, outWidth))
		resultPtr := &result

		// Perform dilated convolution using fp32
		resultData := types.GetTensorData[[]float32](resultPtr)
		tData := types.GetTensorData[[]float32](t)
		kernelData := types.GetTensorData[[]float32](kernel)
		fp32.DilatedConv2D(
			resultData,
			tData,
			kernelData,
			biasData,
			batchSize, inChannels, outChannels, inHeight, inWidth,
			kernelH, kernelW, strideH, strideW, padH, padW, dilationH, dilationW,
		)

		return resultPtr
	default:
		panic(fmt.Sprintf("tensor.DilatedConv2D: unsupported data type: %T", t.Data()))
	}
}

// Conv3D performs 3D convolution
// Input shape: [batch, inChannels, depth, height, width]
// Kernel shape: [outChannels, inChannels, kernelD, kernelH, kernelW]
// Bias shape: [outChannels] (optional, can be nil)
// Stride: [strideD, strideH, strideW]
// Padding: [padD, padH, padW]
// Output shape: [batch, outChannels, outDepth, outHeight, outWidth]
func (t Tensor) Conv3D(kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	if t.shape == nil || kernel == nil || kernel.Shape() == nil {
		return nil
	}
	if !t.IsContiguous() || !allContiguous(kernel, bias) {
		result := t.contiguous().Conv3D(contiguousCopy(kernel), contiguousCopy(bias), stride, padding)
		return result
	}

	tShape := t.Shape()
	kernelShape := kernel.Shape()

	if len(tShape) != 5 {
		panic(fmt.Sprintf("tensor.Conv3D: input must be 5D [batch, inChannels, depth, height, width], got %v", tShape))
	}

	batchSize := tShape[0]
	inChannels := tShape[1]
	depth := tShape[2]
	height := tShape[3]
	width := tShape[4]

	if len(kernelShape) != 5 {
		panic(fmt.Sprintf("tensor.Conv3D: kernel must be 5D [outChannels, inChannels, kernelD, kernelH, kernelW], got %v", kernelShape))
	}

	if kernelShape[1] != inChannels {
		panic(fmt.Sprintf("tensor.Conv3D: kernel inChannels %d doesn't match input inChannels %d", kernelShape[1], inChannels))
	}

	outChannels := kernelShape[0]
	kernelD := kernelShape[2]
	kernelH := kernelShape[3]
	kernelW := kernelShape[4]

	if len(stride) != 3 {
		panic(fmt.Sprintf("tensor.Conv3D: stride must have 3 elements [strideD, strideH, strideW], got %v", stride))
	}
	if len(padding) != 3 {
		panic(fmt.Sprintf("tensor.Conv3D: padding must have 3 elements [padD, padH, padW], got %v", padding))
	}

	strideD := stride[0]
	strideH := stride[1]
	strideW := stride[2]
	padD := padding[0]
	padH := padding[1]
	padW := padding[2]

	outDepth := (depth+2*padD-kernelD)/strideD + 1
	outHeight := (height+2*padH-kernelH)/strideH + 1
	outWidth := (width+2*padW-kernelW)/strideW + 1

	switch t.Data().(type) {
	case []float32:
		var biasData []float32
		if bias != nil && bias.Shape() != nil {
			biasShape := bias.Shape()
			if len(biasShape) == 1 && biasShape[0] == outChannels {
				biasData = types.GetTensorData[[]float32](bias)
			} else {
				panic(fmt.Sprintf("tensor.Conv3D: bias must be 1D [outChannels], got %v", biasShape))
			}
		}

		result := New(t.DataType(), shape.NewShape(batchSize, outChannels, outDepth, outHeight, outWidth))
		resultPtr := &result

		// Perform 3D convolution using fp32
		resultData := types.GetTensorData[[]float32](resultPtr)
		tData := types.GetTensorData[[]float32](t)
		kernelData := types.GetTensorData[[]float32](kernel)
		fp32.Conv3D(
			resultData,
			tData,
			kernelData,
			biasData,
			batchSize, inChannels, outChannels, depth, height, width,
			kernelD, kernelH, kernelW, strideD, strideH, strideW, padD, padH, padW,
		)

		return resultPtr
	default:
		panic(fmt.Sprintf("tensor.Conv3D: unsupported data type: %T", t.Data()))
	}
}
