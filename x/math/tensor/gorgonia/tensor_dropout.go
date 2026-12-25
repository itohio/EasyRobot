// Dropout forward, mask and backward.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// DropoutForward applies dropout mask during forward pass.
func (t Tensor) DropoutForward(dst types.Tensor, mask types.Tensor) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerMask := convertToEager(mask)
	eagerResult := eagerInput.DropoutForward(nil, eagerMask)
	return FromEagerTensor(eagerResult)
}

// DropoutMask creates a dropout mask with given probability and scale.
func (t Tensor) DropoutMask(p, scale float64, rng types.RNG) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerResult := eagerInput.DropoutMask(p, scale, rng)
	return FromEagerTensor(eagerResult)
}

// DropoutBackward computes dropout backward pass.
func (t Tensor) DropoutBackward(dst types.Tensor, gradOutput, mask types.Tensor) types.Tensor {
	eagerInput := t.ToEagerTensor()
	eagerGradOutput := convertToEager(gradOutput)
	eagerMask := convertToEager(mask)
	eagerResult := eagerInput.DropoutBackward(nil, eagerGradOutput, eagerMask)
	return FromEagerTensor(eagerResult)
}
