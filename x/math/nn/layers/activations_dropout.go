// The Dropout layer and its options.

package layers

import (
	"fmt"
	"math/rand"

	"github.com/itohio/EasyRobot/x/math/tensor"
	tensorTypes "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// DropoutOption represents a configuration option for Dropout layer.
type DropoutOption func(*Dropout)

// WithDropoutRate returns a DropoutOption that sets the dropout rate.
func WithDropoutRate(rate float32) DropoutOption {
	return func(d *Dropout) {
		if rate < 0 || rate >= 1 {
			return // Invalid rate, ignore
		}
		d.p = rate
	}
}

// WithTrainingMode returns a DropoutOption that sets the training mode.
func WithTrainingMode(isTraining bool) DropoutOption {
	return func(d *Dropout) {
		d.isTraining = isTraining
	}
}

// WithDropoutRNG returns a DropoutOption that sets the random number generator.
func WithDropoutRNG(rng *rand.Rand) DropoutOption {
	return func(d *Dropout) {
		if rng != nil {
			d.rng = rng
		}
	}
}

// Dropout layer implements dropout regularization as a Layer.
// During training: randomly sets elements to zero with probability p, scales by 1/(1-p).
// During inference: passes input through unchanged.
type Dropout struct {
	Base
	p          float32            // Dropout rate (probability of dropping, 0.0 to 1.0)
	isTraining bool               // Whether in training mode
	mask       tensorTypes.Tensor // Mask stored from forward pass (for backward)
	rng        *rand.Rand         // Random number generator
}

// NewDropout creates a new Dropout layer.
// Default dropout rate is 0.5, default training mode is false (inference).
func NewDropout(name string, opts ...DropoutOption) *Dropout {
	d := &Dropout{
		Base:       NewBase("dropout"),
		p:          0.5,
		isTraining: false,
		rng:        rand.New(rand.NewSource(rand.Int63())),
	}
	d.Base.ParseOptions(WithName(name))

	// Apply options
	for _, opt := range opts {
		opt(d)
	}

	return d
}

// Init initializes the layer.
func (d *Dropout) Init(inputShape shape.Shape) error {
	if len(inputShape) == 0 {
		return fmt.Errorf("Dropout.Init: empty input shape")
	}
	// Output shape is same as input for Dropout
	outputSize := 1
	for _, dim := range inputShape {
		outputSize *= dim
	}
	d.Base.AllocOutput(inputShape, outputSize)
	return nil
}

// Forward computes dropout: during training, randomly zero elements with probability p and scale by 1/(1-p).
// During inference, passes input through unchanged.
func (d *Dropout) Forward(input Tensor) (Tensor, error) {
	if d == nil {
		return nil, fmt.Errorf("Dropout.Forward: nil layer")
	}
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Dropout.Forward: empty input")
	}

	// Store input
	d.Base.StoreInput(input)

	// Get pre-allocated output tensor
	output := d.Base.Output()
	if tensor.IsNil(output) {
		return nil, fmt.Errorf("Dropout.Forward: output not allocated, must call Init first")
	}

	inputSize := input.Size()
	scale := float32(1.0) / (1.0 - d.p)

	if d.isTraining && d.p > 0 {
		// Allocate or reuse mask tensor
		// Use layer's data type for intermediate mask tensor
		if tensor.IsNil(d.mask) || d.mask.Size() != inputSize {
			d.mask = tensor.New(d.Base.DataType(), input.Shape())
		}

		// Generate mask using tensor method
		// Convert float32 to float64 for interface
		d.mask = d.mask.DropoutMask(float64(d.p), float64(scale), d.rng)

		// Copy input to output and apply dropout using tensor method
		// Use Copy instead of Clone (more efficient when destination exists)
		output.Copy(input)
		output = output.DropoutForward(output, d.mask)
	} else {
		// Inference mode: pass through unchanged
		// Use Copy instead of Clone (more efficient when destination exists)
		output.Copy(input)
		// Clear mask (not needed in inference)
		d.mask = nil
	}

	d.Base.StoreOutput(output)
	return output, nil
}

// Backward computes dropout gradient: gradInput = gradOutput * mask.
func (d *Dropout) Backward(gradOutput Tensor) (Tensor, error) {
	if d == nil {
		return nil, fmt.Errorf("Dropout.Backward: nil layer")
	}
	if tensor.IsNil(gradOutput) {
		return nil, fmt.Errorf("Dropout.Backward: empty gradOutput")
	}

	input := d.Base.Input()
	if tensor.IsNil(input) {
		return nil, fmt.Errorf("Dropout.Backward: input not stored, must call Forward first")
	}

	var gradInput Tensor
	if d.isTraining && d.p > 0 && !tensor.IsNil(d.mask) {
		// Training mode: gradInput = gradOutput * mask
		// Use pre-allocated grad tensor if available, otherwise create new one
		gradInput = d.Base.Grad()
		if tensor.IsNil(gradInput) {
			gradInput = tensor.New(gradOutput.DataType(), gradOutput.Shape())
		}
		gradOutput.Multiply(gradInput, d.mask)
	} else {
		// Inference mode or no dropout: pass gradient through unchanged
		// Use pre-allocated grad tensor if available, otherwise use Copy
		gradInput = d.Base.Grad()
		if tensor.IsNil(gradInput) {
			gradInput = tensor.New(gradOutput.DataType(), gradOutput.Shape())
			gradInput.Copy(gradOutput)
		} else {
			gradInput.Copy(gradOutput)
		}
	}

	d.Base.StoreGrad(gradInput)
	return gradInput, nil
}

// OutputShape returns the output shape (same as input shape for Dropout).
func (d *Dropout) OutputShape(inputShape shape.Shape) (shape.Shape, error) {
	outputShape := make([]int, len(inputShape))
	copy(outputShape, inputShape)
	return outputShape, nil
}

// SetTrainingMode sets whether the layer is in training mode.
func (d *Dropout) SetTrainingMode(isTraining bool) {
	d.isTraining = isTraining
}

// TrainingMode returns whether the layer is in training mode.
func (d *Dropout) TrainingMode() bool {
	return d.isTraining
}

// Rate returns the dropout rate.
func (d *Dropout) Rate() float32 {
	return d.p
}
