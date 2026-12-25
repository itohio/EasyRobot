// The Softmax layer.

package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Softmax layer implements softmax activation as a Layer.
type Softmax struct {
	Base
	dim int // Dimension along which to apply softmax
}

// NewSoftmax creates a new Softmax layer for the given dimension.
func NewSoftmax(name string, dim int) *Softmax {
	softmax := &Softmax{
		Base: NewBase("softmax"),
		dim:  dim,
	}
	softmax.Base.ParseOptions(WithName(name))
	return softmax
}

// Init initializes the layer.
func (s *Softmax) Init(inputShape shape.Shape) error {
	if len(inputShape) == 0 {
		return fmt.Errorf("Softmax.Init: empty input shape")
	}
	// Validate dimension
	if s.dim < 0 || s.dim >= len(inputShape) {
		return fmt.Errorf("Softmax.Init: invalid dimension %d for input shape %v", s.dim, inputShape)
	}
	// Output shape is same as input for Softmax
	outputSize := 1
	for _, dim := range inputShape {
		outputSize *= dim
	}
	s.Base.AllocOutput(inputShape, outputSize)

	// No need to pre-allocate scratch tensors - SoftmaxGrad now uses optimized primitive directly

	return nil
}

// Forward computes softmax: output = softmax(input, dim).
func (s *Softmax) Forward(input Tensor) (Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("Softmax.Forward: nil layer")
	}
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Softmax.Forward: empty input")
	}

	// Store input
	s.Base.StoreInput(input)

	// Get pre-allocated output tensor
	output := s.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Softmax.Forward: output not allocated, must call Init first")
	}

	// Apply softmax directly to output
	output = input.Softmax(s.dim, output)

	s.Base.StoreOutput(output)
	return output, nil
}

// Backward computes softmax gradient: gradInput = output * (gradOutput - sum(gradOutput * output)).
func (s *Softmax) Backward(gradOutput Tensor) (Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("Softmax.Backward: nil layer")
	}
	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Softmax.Backward: empty gradOutput")
	}

	input := s.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Softmax.Backward: input not stored, must call Forward first")
	}

	output := s.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Softmax.Backward: output not stored, must call Forward first")
	}

	// Use optimized softmax gradient primitive: gradInput = output * (gradOutput - sum(gradOutput * output))
	// This directly calls fp32.Softmax*Grad, eliminating all intermediate tensors and operations
	gradInput := s.Base.Grad()
	if tensor.IsNil(gradInput) {
		gradInput = tensor.New(output.DataType(), output.Shape())
	}
	output.SoftmaxGrad(gradInput, gradOutput, s.dim)

	s.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape (same as input shape for Softmax).
func (s *Softmax) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	outputShape := make([]int, len(inputShape))
	copy(outputShape, inputShape)
	return outputShape, nil
}
