// The Transpose layer.

package layers

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Transpose represents a layer that transposes dimensions.
// Currently supports 2D transpose only.
type Transpose struct {
	Base
	dims []int // Dimension permutation (empty means default 2D transpose: [1, 0])
}

// NewTranspose creates a new Transpose layer for 2D tensors (default transpose).
func NewTranspose() *Transpose {
	return &Transpose{
		Base: NewBase("transpose"),
		dims: nil, // nil means default 2D transpose
	}
}

// NewTransposeDims creates a new Transpose layer with specific dimension permutation.
func NewTransposeDims(dims ...int) *Transpose {
	return &Transpose{
		Base: NewBase("transpose"),
		dims: append([]int(nil), dims...),
	}
}

// Init initializes the layer.
func (t *Transpose) Init(inputShape shape.Shape) error {
	if t == nil {
		return fmt.Errorf("Transpose.Init: nil layer")
	}

	if len(inputShape) == 0 {
		return fmt.Errorf("Transpose.Init: empty input shape")
	}

	if len(inputShape) != 2 {
		return fmt.Errorf("Transpose.Init: only 2D tensors supported, got shape %v", inputShape)
	}

	// Output shape for 2D transpose: [N, M] -> [M, N]
	outputShape := tensor.NewShape(inputShape[1], inputShape[0])
	outputSize := outputShape[0] * outputShape[1]

	t.Base.AllocOutput(outputShape, outputSize)
	return nil
}

// Forward computes the forward pass.
func (t *Transpose) Forward(input types.Tensor) (types.Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("Transpose.Forward: nil layer")
	}

	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Transpose.Forward: empty input")
	}

	if input.Rank() != 2 {
		return nil, fmt.Errorf("Transpose.Forward: only 2D tensors supported, got shape %v", input.Shape().ToSlice())
	}

	t.Base.StoreInput(input)

	output := t.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Transpose.Forward: output not allocated, must call Init first")
	}

	// Use tensor.Transpose with output as destination
	// For 2D transpose, dims should be [1, 0] to swap dimensions
	transposed := input.Transpose(output, []int{1, 0})
	if transposed == nil {
		return nil, fmt.Errorf("Transpose.Forward: transpose failed")
	}

	t.Base.StoreOutput(output)
	return output, nil
}

// Backward computes gradients w.r.t. input.
func (t *Transpose) Backward(gradOutput types.Tensor) (types.Tensor, error) {
	if t == nil {
		return nil, fmt.Errorf("Transpose.Backward: nil layer")
	}

	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Transpose.Backward: empty gradOutput")
	}

	input := t.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Transpose.Backward: input not stored, must call Forward first")
	}

	// Gradient of transpose is transpose of gradient
	// Use input's data type for input gradient (for correctness in backward pass)
	gradInputTmp := tensor.New(input.DataType(), input.Shape())
	// For 2D transpose, dims should be [1, 0] to swap dimensions
	gradInput := gradOutput.Transpose(gradInputTmp, []int{1, 0})
	if tensor.IsNil(gradInput) {
		return nil, fmt.Errorf("Transpose.Backward: transpose failed")
	}

	t.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape for given input shape.
func (t *Transpose) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	if t == nil {
		return nil, fmt.Errorf("Transpose.OutputShape: nil layer")
	}

	if len(inputShape) == 0 {
		return nil, fmt.Errorf("Transpose.OutputShape: empty input shape")
	}

	if len(inputShape) != 2 {
		return nil, fmt.Errorf("Transpose.OutputShape: only 2D tensors supported, got shape %v", inputShape)
	}

	// Output shape for 2D transpose: [N, M] -> [M, N]
	return tensor.NewShape(inputShape[1], inputShape[0]), nil
}
