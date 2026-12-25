package gocv

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// DropoutForward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "DropoutForward".
func (t Tensor) DropoutForward(dst types.Tensor, mask types.Tensor) types.Tensor {
	panicUnsupported("DropoutForward")
	return nil
}

// DropoutMask is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "DropoutMask".
func (t Tensor) DropoutMask(p, scale float64, rng types.RNG) types.Tensor {
	panicUnsupported("DropoutMask")
	return nil
}

// DropoutBackward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "DropoutBackward".
func (t Tensor) DropoutBackward(dst types.Tensor, gradOutput, mask types.Tensor) types.Tensor {
	panicUnsupported("DropoutBackward")
	return nil
}
