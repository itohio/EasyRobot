package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Tensor is an alias for tensor.Tensor to match the Layer interface.
type Tensor = tensor.Tensor

// ReLU layer implements ReLU activation as a Layer.
type ReLU struct {
	Base
}

// NewReLU creates a new ReLU layer.
func NewReLU(name string) *ReLU {
	relu := &ReLU{
		Base: NewBase("relu"),
	}
	relu.Base.ParseOptions(WithName(name))
	return relu
}

// Init initializes the layer.
func (r *ReLU) Init(inputShape shape.Shape) error {
	if len(inputShape) == 0 {
		return fmt.Errorf("ReLU.Init: empty input shape")
	}
	// Output shape is same as input for ReLU
	outputSize := 1
	for _, dim := range inputShape {
		outputSize *= dim
	}
	r.Base.AllocOutput(inputShape, outputSize)

	// No need to pre-allocate mask tensor - ReLUGrad now uses optimized primitive directly

	return nil
}

// Forward computes ReLU: output = max(0, input).
func (r *ReLU) Forward(input Tensor) (Tensor, error) {
	if r == nil {
		return nil, fmt.Errorf("ReLU.Forward: nil layer")
	}
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("ReLU.Forward: empty input")
	}

	// Store input
	r.Base.StoreInput(input)

	// Get pre-allocated output tensor
	output := r.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("ReLU.Forward: output not allocated, must call Init first")
	}

	// Apply ReLU directly to output
	output = input.ReLU(output)

	r.Base.StoreOutput(output)
	return output, nil
}

// Backward computes ReLU gradient: gradInput = gradOutput * (input > 0 ? 1 : 0).
func (r *ReLU) Backward(gradOutput Tensor) (Tensor, error) {
	if r == nil {
		return nil, fmt.Errorf("ReLU.Backward: nil layer")
	}
	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("ReLU.Backward: empty gradOutput")
	}

	input := r.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("ReLU.Backward: input not stored, must call Forward first")
	}

	// Use optimized ReLU gradient primitive: gradInput = gradOutput * (input > 0 ? 1 : 0)
	// This directly calls fp32.ReLUGrad, eliminating intermediate mask tensor and extra multiply
	gradInput := r.Base.Grad() // Use pre-allocated grad tensor if available
	if tensor.IsNil(gradInput) {
		gradInput = tensor.New(gradOutput.DataType(), gradOutput.Shape())
	}
	input.ReLUGrad(gradInput, gradOutput)

	r.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape (same as input shape for ReLU).
func (r *ReLU) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	outputShape := make([]int, len(inputShape))
	copy(outputShape, inputShape)
	return outputShape, nil
}

// Sigmoid layer implements sigmoid activation as a Layer.
type Sigmoid struct {
	Base
}

// NewSigmoid creates a new Sigmoid layer.
func NewSigmoid(name string) *Sigmoid {
	sigmoid := &Sigmoid{
		Base: NewBase("sigmoid"),
	}
	sigmoid.Base.ParseOptions(WithName(name))
	return sigmoid
}

// Init initializes the layer.
func (s *Sigmoid) Init(inputShape shape.Shape) error {
	if len(inputShape) == 0 {
		return fmt.Errorf("Sigmoid.Init: empty input shape")
	}
	// Output shape is same as input for Sigmoid
	outputSize := 1
	for _, dim := range inputShape {
		outputSize *= dim
	}
	s.Base.AllocOutput(inputShape, outputSize)

	// No need to pre-allocate scratch tensors - SigmoidGrad now uses optimized primitive directly

	return nil
}

// Forward computes sigmoid: output = 1 / (1 + exp(-input)).
func (s *Sigmoid) Forward(input Tensor) (Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("Sigmoid.Forward: nil layer")
	}
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Sigmoid.Forward: empty input")
	}

	// Store input
	s.Base.StoreInput(input)

	// Get pre-allocated output tensor
	output := s.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Sigmoid.Forward: output not allocated, must call Init first")
	}

	// Apply sigmoid directly to output
	output = input.Sigmoid(output)

	s.Base.StoreOutput(output)
	return output, nil
}

// Backward computes sigmoid gradient: gradInput = gradOutput * output * (1 - output).
func (s *Sigmoid) Backward(gradOutput Tensor) (Tensor, error) {
	if s == nil {
		return nil, fmt.Errorf("Sigmoid.Backward: nil layer")
	}
	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Sigmoid.Backward: empty gradOutput")
	}

	input := s.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Sigmoid.Backward: input not stored, must call Forward first")
	}

	output := s.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Sigmoid.Backward: output not stored, must call Forward first")
	}

	// Use optimized sigmoid gradient primitive: gradInput = gradOutput * output * (1 - output)
	// This directly calls fp32.SigmoidGrad, eliminating intermediate tensors and multiple passes
	gradInput := s.Base.Grad() // Use pre-allocated grad tensor if available
	if tensor.IsNil(gradInput) {
		gradInput = tensor.New(gradOutput.DataType(), gradOutput.Shape())
	}
	output.SigmoidGrad(gradInput, gradOutput)

	s.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape (same as input shape for Sigmoid).
func (s *Sigmoid) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	outputShape := make([]int, len(inputShape))
	copy(outputShape, inputShape)
	return outputShape, nil
}

// Tanh layer implements tanh activation as a Layer.
type Tanh struct {
	Base
}

// NewTanh creates a new Tanh layer.
func NewTanh(name string) *Tanh {
	tanh := &Tanh{
		Base: NewBase("tanh"),
	}
	tanh.Base.ParseOptions(WithName(name))
	return tanh
}

// Init initializes the layer.
func (t *Tanh) Init(inputShape shape.Shape) error {
	if len(inputShape) == 0 {
		return fmt.Errorf("Tanh.Init: empty input shape")
	}
	// Output shape is same as input for Tanh
	outputSize := 1
	for _, dim := range inputShape {
		outputSize *= dim
	}
	t.Base.AllocOutput(inputShape, outputSize)

	// No need to pre-allocate scratch tensors - TanhGrad now uses optimized primitive directly

	return nil
}

// Forward computes tanh: output = tanh(input).
func (t *Tanh) Forward(input Tensor) (Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("Tanh.Forward: nil layer")
	}
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Tanh.Forward: empty input")
	}

	// Store input
	t.Base.StoreInput(input)

	// Get pre-allocated output tensor
	output := t.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Tanh.Forward: output not allocated, must call Init first")
	}

	// Apply tanh directly to output
	output = input.Tanh(output)

	t.Base.StoreOutput(output)
	return output, nil
}

// Backward computes tanh gradient: gradInput = gradOutput * (1 - output^2).
func (t *Tanh) Backward(gradOutput Tensor) (Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("Tanh.Backward: nil layer")
	}
	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Tanh.Backward: empty gradOutput")
	}

	input := t.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Tanh.Backward: input not stored, must call Forward first")
	}

	output := t.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Tanh.Backward: output not stored, must call Forward first")
	}

	// Use optimized tanh gradient primitive: gradInput = gradOutput * (1 - output^2)
	// This directly calls fp32.TanhGrad, eliminating intermediate tensors and multiple passes
	gradInput := t.Base.Grad() // Use pre-allocated grad tensor if available
	if tensor.IsNil(gradInput) {
		gradInput = tensor.New(gradOutput.DataType(), gradOutput.Shape())
	}
	output.TanhGrad(gradInput, gradOutput)

	t.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape (same as input shape for Tanh).
func (t *Tanh) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	outputShape := make([]int, len(inputShape))
	copy(outputShape, inputShape)
	return outputShape, nil
}
