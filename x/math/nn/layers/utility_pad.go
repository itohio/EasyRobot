// The Pad layer and its padding modes, with the stride and index helpers it uses.

package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// PaddingMode represents the type of padding.
type PaddingMode int

const (
	// PaddingConstant pads with a constant value (default: 0)
	PaddingConstant PaddingMode = iota
	// PaddingReflect reflects values at boundaries
	PaddingReflect
	// PaddingReplicate replicates edge values
	PaddingReplicate
)

// Pad represents a layer that pads tensor with specified values.
type Pad struct {
	Base
	padding []int       // Padding for each dimension: [padBefore0, padAfter0, padBefore1, padAfter1, ...]
	value   float32     // Constant padding value (for PaddingConstant mode)
	mode    PaddingMode // Padding mode
}

// NewPad creates a new Pad layer with constant padding.
// padding: per-dimension padding [padBefore0, padAfter0, padBefore1, padAfter1, ...]
// value: constant padding value (default: 0)
func NewPad(padding []int, value float32) *Pad {
	if len(padding)%2 != 0 {
		// Invalid padding format
		return nil
	}
	return &Pad{
		Base:    NewBase("pad"),
		padding: append([]int(nil), padding...),
		value:   value,
		mode:    PaddingConstant,
	}
}

// NewPadReflect creates a new Pad layer with reflect padding.
func NewPadReflect(padding []int) *Pad {
	if len(padding)%2 != 0 {
		return nil
	}
	return &Pad{
		Base:    NewBase("pad"),
		padding: append([]int(nil), padding...),
		value:   0,
		mode:    PaddingReflect,
	}
}

// Init initializes the layer.
func (p *Pad) Init(inputShape shape.Shape) error {
	if p == nil {
		return fmt.Errorf("Pad.Init: nil layer")
	}

	if len(inputShape) == 0 {
		return fmt.Errorf("Pad.Init: empty input shape")
	}

	if len(p.padding) != 2*len(inputShape) {
		return fmt.Errorf("Pad.Init: padding length %d doesn't match input dimensions %d", len(p.padding), len(inputShape))
	}

	outputShape := make([]int, len(inputShape))
	for i := range inputShape {
		outputShape[i] = inputShape[i] + p.padding[2*i] + p.padding[2*i+1]
		if outputShape[i] < 0 {
			return fmt.Errorf("Pad.Init: invalid output dimension %d for input shape %v", outputShape[i], inputShape)
		}
	}

	outputSize := 1
	for _, dim := range outputShape {
		outputSize *= dim
	}

	p.Base.AllocOutput(outputShape, outputSize)
	return nil
}

// Forward computes the forward pass.
func (p *Pad) Forward(input types.Tensor) (types.Tensor, error) {
	if p == nil {
		return nil, fmt.Errorf("Pad.Forward: nil layer")
	}

	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Pad.Forward: empty input")
	}

	p.Base.StoreInput(input)

	output := p.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Pad.Forward: output not allocated, must call Init first")
	}

	// Initialize output with padding value using Elements iterator
	for elem := range output.Elements() {
		// Convert float32 to float64 for Set interface
		elem.Set(float64(p.value))
	}

	// Copy input data to the appropriate position in output
	p.applyPadding(input, output)

	p.Base.StoreOutput(output)
	return output, nil
}

// applyPadding copies input data to output with padding.
func (p *Pad) applyPadding(input, output types.Tensor) {
	// Compute strides for both tensors
	inputStrides := computeStrides(input.Shape().ToSlice())
	outputStrides := computeStrides(output.Shape().ToSlice())

	// Recursively copy data with padding offset using tensor methods
	p.copyWithPadding(input.Shape().ToSlice(), input, inputStrides, 0, output.Shape().ToSlice(), output, outputStrides, make([]int, output.Rank()), 0)
}

// computeStrides computes row-major strides from shape.
func computeStrides(shape []int) []int {
	if len(shape) == 0 {
		return nil
	}
	strides := make([]int, len(shape))
	stride := 1
	for i := len(shape) - 1; i >= 0; i-- {
		strides[i] = stride
		stride *= shape[i]
	}
	return strides
}

// copyWithPadding recursively copies input data to output with padding.
func (p *Pad) copyWithPadding(inputShape []int, inputTensor types.Tensor, inputStrides []int, inputOffset int,
	outputShape []int, outputTensor types.Tensor, outputStrides []int, outputIdx []int, dim int) {
	if dim == len(inputShape) {
		// Base case: copy single element using tensor methods
		inputIndices := computeIndices(inputShape, inputStrides, inputOffset)
		outputIndices := make([]int, len(outputIdx))
		copy(outputIndices, outputIdx)
		outputTensor.SetAt(inputTensor.At(inputIndices...), outputIndices...)
		return
	}

	padBefore := p.padding[2*dim]
	// Iterate over input range
	for i := 0; i < inputShape[dim]; i++ {
		outputIdx[dim] = padBefore + i
		newInputOffset := inputOffset + i*inputStrides[dim]
		p.copyWithPadding(inputShape, inputTensor, inputStrides, newInputOffset,
			outputShape, outputTensor, outputStrides, outputIdx, dim+1)
	}
}

// Backward computes gradients w.r.t. input (unpad the gradient).
func (p *Pad) Backward(gradOutput types.Tensor) (types.Tensor, error) {
	if p == nil {
		return nil, fmt.Errorf("Pad.Backward: nil layer")
	}

	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Pad.Backward: empty gradOutput")
	}

	input := p.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Pad.Backward: input not stored, must call Forward first")
	}

	// Use input's data type for input gradient (for correctness in backward pass)
	gradInput := tensor.New(input.DataType(), input.Shape())

	// Extract gradient from padded region using tensor methods
	inputStrides := computeStrides(input.Shape().ToSlice())
	outputStrides := computeStrides(gradOutput.Shape().ToSlice())
	p.extractGradient(input.Shape().ToSlice(), gradInput, inputStrides, 0,
		gradOutput.Shape().ToSlice(), gradOutput, outputStrides, make([]int, gradOutput.Rank()), 0)

	p.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// extractGradient extracts gradient from padded output.
func (p *Pad) extractGradient(inputShape []int, inputTensor types.Tensor, inputStrides []int, inputOffset int,
	outputShape []int, outputTensor types.Tensor, outputStrides []int, outputIdx []int, dim int) {
	if dim == len(inputShape) {
		// Base case: copy single element using tensor methods
		inputIndices := computeIndices(inputShape, inputStrides, inputOffset)
		outputIndices := make([]int, len(outputIdx))
		copy(outputIndices, outputIdx)
		inputTensor.SetAt(outputTensor.At(outputIndices...), inputIndices...)
		return
	}

	padBefore := p.padding[2*dim]
	// Iterate over input range
	for i := 0; i < inputShape[dim]; i++ {
		outputIdx[dim] = padBefore + i
		newInputOffset := inputOffset + i*inputStrides[dim]
		p.extractGradient(inputShape, inputTensor, inputStrides, newInputOffset,
			outputShape, outputTensor, outputStrides, outputIdx, dim+1)
	}
}

// computeIndices converts a linear offset with strides to multi-dimensional indices.
func computeIndices(shape []int, strides []int, offset int) []int {
	indices := make([]int, len(shape))
	remaining := offset
	for i := 0; i < len(shape); i++ {
		indices[i] = remaining / strides[i]
		remaining = remaining % strides[i]
	}
	return indices
}

// OutputShape returns the output shape for given input shape.
func (p *Pad) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	if p == nil {
		return nil, fmt.Errorf("Pad.OutputShape: nil layer")
	}

	if len(inputShape) == 0 {
		return nil, fmt.Errorf("Pad.OutputShape: empty input shape")
	}

	if len(p.padding) != 2*len(inputShape) {
		return nil, fmt.Errorf("Pad.OutputShape: padding length %d doesn't match input dimensions %d", len(p.padding), len(inputShape))
	}

	outputShape := make([]int, len(inputShape))
	for i := range inputShape {
		outputShape[i] = inputShape[i] + p.padding[2*i] + p.padding[2*i+1]
		if outputShape[i] < 0 {
			return nil, fmt.Errorf("Pad.OutputShape: invalid output dimension %d", outputShape[i])
		}
	}

	return outputShape, nil
}
