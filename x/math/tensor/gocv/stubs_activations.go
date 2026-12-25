package gocv

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// ReLU is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "ReLU".
func (t Tensor) ReLU(dst types.Tensor) types.Tensor {
	panicUnsupported("ReLU")
	return nil
}

// Sigmoid is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Sigmoid".
func (t Tensor) Sigmoid(dst types.Tensor) types.Tensor {
	panicUnsupported("Sigmoid")
	return nil
}

// Tanh is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Tanh".
func (t Tensor) Tanh(dst types.Tensor) types.Tensor {
	panicUnsupported("Tanh")
	return nil
}

// Softmax is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Softmax".
func (t Tensor) Softmax(dim int, dst types.Tensor) types.Tensor {
	panicUnsupported("Softmax")
	return nil
}

// ReLU6 is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ReLU6".
func (t Tensor) ReLU6(dst types.Tensor) types.Tensor {
	panicUnsupported("ReLU6")
	return nil
}

// LeakyReLU is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "LeakyReLU".
func (t Tensor) LeakyReLU(dst types.Tensor, alpha float64) types.Tensor {
	panicUnsupported("LeakyReLU")
	return nil
}

// ELU is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "ELU".
func (t Tensor) ELU(dst types.Tensor, alpha float64) types.Tensor {
	panicUnsupported("ELU")
	return nil
}

// Softplus is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Softplus".
func (t Tensor) Softplus(dst types.Tensor) types.Tensor {
	panicUnsupported("Softplus")
	return nil
}

// Swish is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Swish".
func (t Tensor) Swish(dst types.Tensor) types.Tensor {
	panicUnsupported("Swish")
	return nil
}

// GELU is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "GELU".
func (t Tensor) GELU(dst types.Tensor) types.Tensor {
	panicUnsupported("GELU")
	return nil
}

// ReLUGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ReLUGrad".
func (t Tensor) ReLUGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	panicUnsupported("ReLUGrad")
	return nil
}

// SigmoidGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "SigmoidGrad".
func (t Tensor) SigmoidGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	panicUnsupported("SigmoidGrad")
	return nil
}

// TanhGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "TanhGrad".
func (t Tensor) TanhGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	panicUnsupported("TanhGrad")
	return nil
}

// SoftmaxGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "SoftmaxGrad".
func (t Tensor) SoftmaxGrad(dst types.Tensor, gradOutput types.Tensor, dim int) types.Tensor {
	panicUnsupported("SoftmaxGrad")
	return nil
}
