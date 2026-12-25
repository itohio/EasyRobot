package gocv

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// BatchNormForward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "BatchNormForward".
func (t Tensor) BatchNormForward(dst types.Tensor, gamma, beta types.Tensor, eps float64) types.Tensor {
	panicUnsupported("BatchNormForward")
	return nil
}

// BatchNormGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "BatchNormGrad".
func (t Tensor) BatchNormGrad(gradInputDst, gradGammaDst, gradBetaDst, gradOutput, input, gamma types.Tensor, eps float64) (types.Tensor, types.Tensor, types.Tensor) {
	panicUnsupported("BatchNormGrad")
	return nil, nil, nil
}

// LayerNormForward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "LayerNormForward".
func (t Tensor) LayerNormForward(dst types.Tensor, gamma, beta types.Tensor, eps float64) types.Tensor {
	panicUnsupported("LayerNormForward")
	return nil
}

// LayerNormGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "LayerNormGrad".
func (t Tensor) LayerNormGrad(gradInputDst, gradGammaDst, gradBetaDst, gradOutput, input, gamma types.Tensor, eps float64) (types.Tensor, types.Tensor, types.Tensor) {
	panicUnsupported("LayerNormGrad")
	return nil, nil, nil
}

// RMSNormForward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "RMSNormForward".
func (t Tensor) RMSNormForward(dst types.Tensor, gamma types.Tensor, eps float64) types.Tensor {
	panicUnsupported("RMSNormForward")
	return nil
}

// RMSNormGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "RMSNormGrad".
func (t Tensor) RMSNormGrad(gradInputDst, gradGammaDst, gradOutput, input, gamma types.Tensor, eps float64) (types.Tensor, types.Tensor) {
	panicUnsupported("RMSNormGrad")
	return nil, nil
}

// InstanceNorm2D is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "InstanceNorm2D".
func (t Tensor) InstanceNorm2D(dst types.Tensor, gamma, beta types.Tensor, eps float64) types.Tensor {
	panicUnsupported("InstanceNorm2D")
	return nil
}

// InstanceNorm2DGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "InstanceNorm2DGrad".
func (t Tensor) InstanceNorm2DGrad(gradInputDst, gradGammaDst, gradBetaDst, gradOutput, input, gamma types.Tensor, eps float64) (types.Tensor, types.Tensor, types.Tensor) {
	panicUnsupported("InstanceNorm2DGrad")
	return nil, nil, nil
}

// GroupNormForward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "GroupNormForward".
func (t Tensor) GroupNormForward(dst types.Tensor, gamma, beta types.Tensor, numGroups int, eps float64) types.Tensor {
	panicUnsupported("GroupNormForward")
	return nil
}

// GroupNormGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "GroupNormGrad".
func (t Tensor) GroupNormGrad(gradInputDst, gradGammaDst, gradBetaDst, gradOutput, input, gamma types.Tensor, numGroups int, eps float64) (types.Tensor, types.Tensor, types.Tensor) {
	panicUnsupported("GroupNormGrad")
	return nil, nil, nil
}
