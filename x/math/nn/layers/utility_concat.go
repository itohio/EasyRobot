// The Concatenate layer: single and multiple inputs, forward and backward.

package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Concatenate represents a layer that concatenates multiple tensors along a dimension.
// Note: This layer breaks the standard Layer interface pattern due to multiple inputs.
type Concatenate struct {
	Base
	dim    int            // Dimension along which to concatenate
	inputs []types.Tensor // Stored inputs for concatenation
	shapes [][]int        // Shapes of inputs (for Init)
}

// NewConcatenate creates a new Concatenate layer.
// dim: dimension along which to concatenate (0-based)
func NewConcatenate(dim int) *Concatenate {
	return &Concatenate{
		Base: NewBase("concatenate"),
		dim:  dim,
	}
}

// SetInputs sets the input tensors for concatenation.
func (c *Concatenate) SetInputs(inputs []types.Tensor) {
	c.inputs = make([]types.Tensor, len(inputs))
	c.shapes = make([][]int, len(inputs))
	for i, input := range inputs {
		c.inputs[i] = input
		c.shapes[i] = input.Shape().ToSlice()
	}
}

// Init initializes the layer with a single input shape.
// For multiple inputs, call InitMulti instead or set inputs via SetInputs before Forward.
// This method is for Layer interface compatibility - actual initialization happens in ForwardMulti.
func (c *Concatenate) Init(inputShape shape.Shape) error {
	if c == nil {
		return fmt.Errorf("Concatenate.Init: nil layer")
	}

	if len(inputShape) == 0 {
		return fmt.Errorf("Concatenate.Init: empty input shape")
	}

	// Store shape for reference, but output shape will be computed from actual inputs
	c.shapes = [][]int{inputShape}
	return nil
}

// InitMulti initializes the layer with multiple input shapes.
func (c *Concatenate) InitMulti(inputShapes [][]int) error {
	if c == nil {
		return fmt.Errorf("Concatenate.InitMulti: nil layer")
	}

	if len(inputShapes) == 0 {
		return fmt.Errorf("Concatenate.InitMulti: no input shapes provided")
	}

	if len(inputShapes[0]) == 0 {
		return fmt.Errorf("Concatenate.InitMulti: empty input shape")
	}

	// Validate all shapes are compatible
	ndims := len(inputShapes[0])
	for i, shape := range inputShapes {
		if len(shape) != ndims {
			return fmt.Errorf("Concatenate.InitMulti: incompatible shapes: shape[0] has %d dims, shape[%d] has %d dims",
				ndims, i, len(shape))
		}
		for j, dim := range shape {
			if j != c.dim && dim != inputShapes[0][j] {
				return fmt.Errorf("Concatenate.InitMulti: incompatible shapes: dimension %d differs", j)
			}
		}
	}

	// Compute output shape
	outputShape := make([]int, ndims)
	copy(outputShape, inputShapes[0])
	for i := 1; i < len(inputShapes); i++ {
		outputShape[c.dim] += inputShapes[i][c.dim]
	}

	outputSize := 1
	for _, dim := range outputShape {
		outputSize *= dim
	}

	c.shapes = inputShapes
	c.Base.AllocOutput(outputShape, outputSize)
	return nil
}

// Forward computes the forward pass with stored inputs.
// If inputs are not set via SetInputs, initializes from the provided input and stored shapes.
func (c *Concatenate) Forward(input types.Tensor) (types.Tensor, error) {
	if c == nil {
		return nil, fmt.Errorf("Concatenate.Forward: nil layer")
	}

	if len(c.inputs) == 0 {
		return nil, fmt.Errorf("Concatenate.Forward: no inputs set, use SetInputs or ForwardMulti")
	}

	return c.ForwardMulti(c.inputs)
}

// ForwardMulti concatenates multiple input tensors.
func (c *Concatenate) ForwardMulti(inputs []types.Tensor) (types.Tensor, error) {
	if c == nil {
		return nil, fmt.Errorf("Concatenate.ForwardMulti: nil layer")
	}

	if len(inputs) == 0 {
		return nil, fmt.Errorf("Concatenate.ForwardMulti: no inputs provided")
	}

	// Validate inputs
	for i, input := range inputs {
		if tensor.IsNil(input) {
			return nil, fmt.Errorf("Concatenate.ForwardMulti: empty input[%d]", i)
		}
	}

	// Store inputs
	c.inputs = make([]types.Tensor, len(inputs))
	copy(c.inputs, inputs)

	output := c.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Concatenate.ForwardMulti: output not allocated, must call Init first")
	}

	// Concatenate along the specified dimension
	c.concatenateTensors(inputs, output)

	c.Base.StoreOutput(output)
	return output, nil
}

// concatenateTensors concatenates multiple tensors along the specified dimension.
func (c *Concatenate) concatenateTensors(inputs []types.Tensor, output types.Tensor) {
	// Compute output offset for each input
	outputOffset := 0
	inputStrides := make([][]int, len(inputs))
	outputStrides := computeStrides(output.Shape().ToSlice())

	for i, input := range inputs {
		inputStrides[i] = computeStrides(input.Shape().ToSlice())
	}

	// For each input, copy its data to the appropriate position in output
	for inputIdx, input := range inputs {
		c.copyTensorToOutput(input, inputStrides[inputIdx], output, outputStrides, outputOffset, 0, make([]int, input.Rank()))
		// Update offset for next input along concatenation dimension
		if inputIdx < len(inputs)-1 {
			// Compute size of this input along concatenation dimension
			inputSize := 1
			inputShape := input.Shape().ToSlice()
			for i := 0; i < len(inputShape); i++ {
				if i == c.dim {
					inputSize *= inputShape[i]
				}
			}
			outputOffset += inputSize * outputStrides[c.dim]
		}
	}
}

// copyTensorToOutput copies tensor data to output at given offset.
func (c *Concatenate) copyTensorToOutput(input types.Tensor, inputStrides []int,
	output types.Tensor, outputStrides []int, outputOffset int, dim int, indices []int) {
	inputShape := input.Shape().ToSlice()
	outputShape := output.Shape().ToSlice()
	if dim == len(inputShape) {
		// Base case: copy single element using tensor methods
		// Compute input indices from strides
		inputIndices := make([]int, len(indices))
		copy(inputIndices, indices)

		// Compute output indices, accounting for concatenation dimension offset
		outputIndices := make([]int, len(indices))
		copy(outputIndices, indices)
		for i := range indices {
			if i == c.dim {
				// Use computeIndices to get the correct position along concatenation dimension
				offsetIndices := computeIndices(outputShape, outputStrides, outputOffset)
				outputIndices[i] = offsetIndices[i] + indices[i]
			} else {
				outputIndices[i] = indices[i]
			}
		}
		output.SetAt(input.At(inputIndices...), outputIndices...)
		return
	}

	// Recursive case: iterate over current dimension
	for i := 0; i < inputShape[dim]; i++ {
		if len(indices) <= dim {
			indices = append(indices, i)
		} else {
			indices[dim] = i
		}
		c.copyTensorToOutput(input, inputStrides, output, outputStrides, outputOffset, dim+1, indices)
	}
}

// Backward splits the gradient and returns gradients for each input.
// Returns a single gradient tensor (this is a limitation - ideally should return multiple).
// For proper multi-input backward, use BackwardMulti.
func (c *Concatenate) Backward(gradOutput types.Tensor) (types.Tensor, error) {
	if c == nil {
		return nil, fmt.Errorf("Concatenate.Backward: nil layer")
	}

	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Concatenate.Backward: empty gradOutput")
	}

	if len(c.inputs) == 0 {
		return nil, fmt.Errorf("Concatenate.Backward: no inputs stored, must call Forward first")
	}

	// For single gradient return, return gradient for first input
	grads, err := c.BackwardMulti(gradOutput)
	if err != nil || len(grads) == 0 {
		return nil, err
	}

	return grads[0], nil
}

// BackwardMulti splits the gradient and returns gradients for each input.
func (c *Concatenate) BackwardMulti(gradOutput types.Tensor) ([]types.Tensor, error) {
	if c == nil {
		return nil, fmt.Errorf("Concatenate.BackwardMulti: nil layer")
	}

	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Concatenate.BackwardMulti: empty gradOutput")
	}

	if len(c.inputs) == 0 {
		return nil, fmt.Errorf("Concatenate.BackwardMulti: no inputs stored, must call Forward first")
	}

	grads := make([]types.Tensor, len(c.inputs))
	outputStrides := computeStrides(gradOutput.Shape().ToSlice())

	// Split gradient for each input
	outputOffset := 0
	for i, input := range c.inputs {
		// Use input's data type for input gradient (for correctness in backward pass)
		grads[i] = tensor.New(input.DataType(), input.Shape())

		inputStrides := computeStrides(input.Shape().ToSlice())
		// Extract gradient slice for this input
		c.extractGradientSlice(gradOutput, outputStrides, outputOffset,
			grads[i], inputStrides, 0, make([]int, input.Rank()))

		// Update offset for next input
		if i < len(c.inputs)-1 {
			inputSize := 1
			inputShape := input.Shape().ToSlice()
			for j := 0; j < len(inputShape); j++ {
				if j == c.dim {
					inputSize *= inputShape[j]
				}
			}
			outputOffset += inputSize * outputStrides[c.dim]
		}
	}

	// Store first gradient (for Layer interface compatibility)
	if len(grads) > 0 {
		c.Base.StoreGrad(grads[0])
	}

	return grads, nil
}

// extractGradientSlice extracts a slice of gradient for one input.
func (c *Concatenate) extractGradientSlice(gradOutput types.Tensor, outputStrides []int, outputOffset int,
	gradInput types.Tensor, inputStrides []int, dim int, indices []int) {
	gradInputShape := gradInput.Shape().ToSlice()
	gradOutputShape := gradOutput.Shape().ToSlice()
	if dim == len(gradInputShape) {
		// Base case: copy single element using tensor methods
		// Compute input indices from strides
		inputIndices := make([]int, len(indices))
		copy(inputIndices, indices)

		// Compute output indices, accounting for concatenation dimension offset
		outputIndices := make([]int, len(indices))
		copy(outputIndices, indices)
		for i := range indices {
			if i == c.dim {
				// Use computeIndices to get the correct position along concatenation dimension
				offsetIndices := computeIndices(gradOutputShape, outputStrides, outputOffset)
				outputIndices[i] = offsetIndices[i] + indices[i]
			} else {
				outputIndices[i] = indices[i]
			}
		}
		gradInput.SetAt(gradOutput.At(outputIndices...), inputIndices...)
		return
	}

	// Recursive case
	for i := 0; i < gradInputShape[dim]; i++ {
		if len(indices) <= dim {
			indices = append(indices, i)
		} else {
			indices[dim] = i
		}
		c.extractGradientSlice(gradOutput, outputStrides, outputOffset, gradInput, inputStrides, dim+1, indices)
	}
}

// OutputShape returns the output shape for given input shapes.
func (c *Concatenate) OutputShape(inputShapes [][]int) ([]int, error) {
	if c == nil {
		return nil, fmt.Errorf("Concatenate.OutputShape: nil layer")
	}

	if len(inputShapes) == 0 {
		return nil, fmt.Errorf("Concatenate.OutputShape: no input shapes provided")
	}

	if len(inputShapes[0]) == 0 {
		return nil, fmt.Errorf("Concatenate.OutputShape: empty input shape")
	}

	ndims := len(inputShapes[0])
	for _, shape := range inputShapes {
		if len(shape) != ndims {
			return nil, fmt.Errorf("Concatenate.OutputShape: incompatible shapes")
		}
		for j, dim := range shape {
			if j != c.dim && dim != inputShapes[0][j] {
				return nil, fmt.Errorf("Concatenate.OutputShape: incompatible shapes")
			}
		}
	}

	outputShape := make([]int, ndims)
	copy(outputShape, inputShapes[0])
	for i := 1; i < len(inputShapes); i++ {
		outputShape[c.dim] += inputShapes[i][c.dim]
	}

	return outputShape, nil
}
