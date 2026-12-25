// Unsqueeze and Squeeze layers: inserting and removing size-1 dimensions.

package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Unsqueeze represents a layer that adds a dimension at the specified position.
type Unsqueeze struct {
	Base
	dim int // Dimension index where to add the new dimension
}

// NewUnsqueeze creates a new Unsqueeze layer.
// dim: dimension index where to insert (0-based, can be negative for counting from end)
func NewUnsqueeze(dim int) *Unsqueeze {
	return &Unsqueeze{
		Base: NewBase("unsqueeze"),
		dim:  dim,
	}
}

// Init initializes the layer.
func (u *Unsqueeze) Init(inputShape shape.Shape) error {
	if u == nil {
		return fmt.Errorf("Unsqueeze.Init: nil layer")
	}

	if len(inputShape) == 0 {
		return fmt.Errorf("Unsqueeze.Init: empty input shape")
	}

	outputShape := u.computeOutputShape(inputShape)
	if outputShape == nil {
		return fmt.Errorf("Unsqueeze.Init: invalid dimension %d for input shape %v", u.dim, inputShape)
	}

	outputSize := 1
	for _, dim := range outputShape {
		outputSize *= dim
	}

	u.Base.AllocOutput(outputShape, outputSize)
	return nil
}

// computeOutputShape computes the output shape after adding dimension.
func (u *Unsqueeze) computeOutputShape(inputShape shape.Shape) shape.Shape {
	dim := u.dim
	if dim < 0 {
		dim = len(inputShape) + 1 + dim
	}

	if dim < 0 || dim > len(inputShape) {
		return nil
	}

	outputShape := make([]int, 0, len(inputShape)+1)
	outputShape = append(outputShape, inputShape[:dim]...)
	outputShape = append(outputShape, 1)
	outputShape = append(outputShape, inputShape[dim:]...)
	return outputShape
}

// Forward computes the forward pass.
func (u *Unsqueeze) Forward(input types.Tensor) (types.Tensor, error) {
	if u == nil {
		return nil, fmt.Errorf("Unsqueeze.Forward: nil layer")
	}

	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Unsqueeze.Forward: empty input")
	}

	u.Base.StoreInput(input)

	output := u.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Unsqueeze.Forward: output not allocated, must call Init first")
	}

	// Unsqueeze is just a reshape - copy data
	if input.Size() != output.Size() {
		return nil, fmt.Errorf("Unsqueeze.Forward: input size %d doesn't match output size %d",
			input.Size(), output.Size())
	}
	// Copy data using optimized Tensor.Copy method
	inputReshaped := input.Reshape(nil, output.Shape())
	output.Copy(inputReshaped)

	u.Base.StoreOutput(output)
	return output, nil
}

// Backward computes gradients w.r.t. input.
func (u *Unsqueeze) Backward(gradOutput types.Tensor) (types.Tensor, error) {
	if u == nil {
		return nil, fmt.Errorf("Unsqueeze.Backward: nil layer")
	}

	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Unsqueeze.Backward: empty gradOutput")
	}

	input := u.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Unsqueeze.Backward: input not stored, must call Forward first")
	}

	// Use input's data type for input gradient (for correctness in backward pass)
	gradInput := tensor.New(input.DataType(), input.Shape())

	if gradOutput.Size() != gradInput.Size() {
		return nil, fmt.Errorf("Unsqueeze.Backward: gradOutput size %d doesn't match input size %d",
			gradOutput.Size(), gradInput.Size())
	}
	// Copy data using optimized Tensor.Copy method
	gradInput.Copy(gradOutput.Reshape(nil, gradInput.Shape())) // same elements, the input's shape

	u.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape for given input shape.
func (u *Unsqueeze) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	if u == nil {
		return nil, fmt.Errorf("Unsqueeze.OutputShape: nil layer")
	}

	if len(inputShape) == 0 {
		return nil, fmt.Errorf("Unsqueeze.OutputShape: empty input shape")
	}

	outputShape := u.computeOutputShape(inputShape)
	if outputShape == nil {
		return nil, fmt.Errorf("Unsqueeze.OutputShape: invalid dimension %d for input shape %v", u.dim, inputShape)
	}

	return outputShape, nil
}

// Squeeze represents a layer that removes dimensions of size 1.
type Squeeze struct {
	Base
	dims []int // Specific dimensions to squeeze (nil means squeeze all size-1 dims)
}

// NewSqueeze creates a new Squeeze layer that removes all dimensions of size 1.
func NewSqueeze() *Squeeze {
	return &Squeeze{
		Base: NewBase("squeeze"),
		dims: nil,
	}
}

// NewSqueezeDims creates a new Squeeze layer that removes specific dimensions (must be size 1).
func NewSqueezeDims(dims ...int) *Squeeze {
	return &Squeeze{
		Base: NewBase("squeeze"),
		dims: append([]int(nil), dims...),
	}
}

// Init initializes the layer.
func (s *Squeeze) Init(inputShape shape.Shape) error {
	if s == nil {
		return fmt.Errorf("Squeeze.Init: nil layer")
	}

	if len(inputShape) == 0 {
		return fmt.Errorf("Squeeze.Init: empty input shape")
	}

	outputShape := s.computeOutputShape(inputShape)
	if outputShape == nil {
		return fmt.Errorf("Squeeze.Init: cannot squeeze input shape %v", inputShape)
	}

	outputSize := 1
	for _, dim := range outputShape {
		outputSize *= dim
	}

	s.Base.AllocOutput(outputShape, outputSize)
	return nil
}

// computeOutputShape computes the output shape after removing size-1 dimensions.
func (s *Squeeze) computeOutputShape(inputShape shape.Shape) shape.Shape {
	if s.dims == nil {
		// Remove all dimensions of size 1
		outputShape := make([]int, 0, len(inputShape))
		for _, dim := range inputShape {
			if dim != 1 {
				outputShape = append(outputShape, dim)
			}
		}
		return outputShape
	}

	// Remove specific dimensions (must be size 1)
	outputShape := make([]int, 0, len(inputShape))
	for i, dim := range inputShape {
		shouldRemove := false
		for _, removeDim := range s.dims {
			actualDim := removeDim
			if actualDim < 0 {
				actualDim = len(inputShape) + actualDim
			}
			if actualDim == i {
				if dim != 1 {
					return nil // Cannot squeeze dimension that is not size 1
				}
				shouldRemove = true
				break
			}
		}
		if !shouldRemove {
			outputShape = append(outputShape, dim)
		}
	}
	return outputShape
}

// Forward computes the forward pass.
func (s *Squeeze) Forward(input types.Tensor) (types.Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("Squeeze.Forward: nil layer")
	}

	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Squeeze.Forward: empty input")
	}

	s.Base.StoreInput(input)

	output := s.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Squeeze.Forward: output not allocated, must call Init first")
	}

	// Squeeze is just a reshape - copy data
	if input.Size() != output.Size() {
		return nil, fmt.Errorf("Squeeze.Forward: input size %d doesn't match output size %d",
			input.Size(), output.Size())
	}
	// Copy data using optimized Tensor.Copy method
	inputReshaped := input.Reshape(nil, output.Shape())
	output.Copy(inputReshaped)

	s.Base.StoreOutput(output)
	return output, nil
}

// Backward computes gradients w.r.t. input.
func (s *Squeeze) Backward(gradOutput types.Tensor) (types.Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("Squeeze.Backward: nil layer")
	}

	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Squeeze.Backward: empty gradOutput")
	}

	input := s.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Squeeze.Backward: input not stored, must call Forward first")
	}

	// Use input's data type for input gradient (for correctness in backward pass)
	gradInput := tensor.New(input.DataType(), input.Shape())

	if gradOutput.Size() != gradInput.Size() {
		return nil, fmt.Errorf("Squeeze.Backward: gradOutput size %d doesn't match input size %d",
			gradOutput.Size(), gradInput.Size())
	}
	// Copy data using optimized Tensor.Copy method
	gradInput.Copy(gradOutput.Reshape(nil, gradInput.Shape())) // same elements, the input's shape

	s.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape for given input shape.
func (s *Squeeze) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	if s == nil {
		return nil, fmt.Errorf("Squeeze.OutputShape: nil layer")
	}

	if len(inputShape) == 0 {
		return nil, fmt.Errorf("Squeeze.OutputShape: empty input shape")
	}

	outputShape := s.computeOutputShape(inputShape)
	if outputShape == nil {
		return nil, fmt.Errorf("Squeeze.OutputShape: cannot squeeze input shape %v", inputShape)
	}

	return outputShape, nil
}
