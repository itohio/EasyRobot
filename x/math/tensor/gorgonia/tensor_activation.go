// Activations and their gradients.

package gorgonia

import (
	"math"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"gorgonia.org/tensor"
)

// ReLU applies Rectified Linear Unit activation.
func (t Tensor) ReLU(dst types.Tensor) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			if data[i] < 0 {
				data[i] = 0
			}
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			if data[i] < 0 {
				data[i] = 0
			}
		}
	default:
		panic("gorgonia.Tensor.ReLU: unsupported data type")
	}

	return target
}

// Sigmoid applies sigmoid activation.
func (t Tensor) Sigmoid(dst types.Tensor) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			data[i] = float32(1.0 / (1.0 + math.Exp(-float64(data[i]))))
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] = 1.0 / (1.0 + math.Exp(-data[i]))
		}
	default:
		panic("gorgonia.Tensor.Sigmoid: unsupported data type")
	}

	return target
}

// Tanh applies hyperbolic tangent activation.
func (t Tensor) Tanh(dst types.Tensor) types.Tensor {
	result, err := tensor.Tanh(&t.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Softmax applies softmax activation along the specified dimension.
func (t Tensor) Softmax(dim int, dst types.Tensor) types.Tensor {
	// For now, implement simple softmax over last dimension
	// Full multi-dim softmax is complex - this handles common case
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	shape := target.Shape()
	if dim < 0 {
		dim = len(shape) + dim
	}

	// TODO: Implement proper multi-dimensional softmax
	// For now, just implement simple last-dimension softmax
	size := target.Size()

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		// Find max for numerical stability
		maxVal := data[0]
		for i := 1; i < size; i++ {
			if data[i] > maxVal {
				maxVal = data[i]
			}
		}
		// Compute exp and sum
		var sum float32
		for i := 0; i < size; i++ {
			data[i] = float32(math.Exp(float64(data[i] - maxVal)))
			sum += data[i]
		}
		// Normalize
		for i := 0; i < size; i++ {
			data[i] /= sum
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		// Find max for numerical stability
		maxVal := data[0]
		for i := 1; i < size; i++ {
			if data[i] > maxVal {
				maxVal = data[i]
			}
		}
		// Compute exp and sum
		var sum float64
		for i := 0; i < size; i++ {
			data[i] = math.Exp(data[i] - maxVal)
			sum += data[i]
		}
		// Normalize
		for i := 0; i < size; i++ {
			data[i] /= sum
		}
	default:
		panic("gorgonia.Tensor.Softmax: unsupported data type")
	}

	return target
}

// ReLU6 applies ReLU6 activation (clamps between 0 and 6).
func (t Tensor) ReLU6(dst types.Tensor) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			if data[i] < 0 {
				data[i] = 0
			} else if data[i] > 6 {
				data[i] = 6
			}
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			if data[i] < 0 {
				data[i] = 0
			} else if data[i] > 6 {
				data[i] = 6
			}
		}
	default:
		panic("gorgonia.Tensor.ReLU6: unsupported data type")
	}

	return target
}

// LeakyReLU applies Leaky ReLU activation.
func (t Tensor) LeakyReLU(dst types.Tensor, alpha float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		a := float32(alpha)
		for i := range data {
			if data[i] < 0 {
				data[i] = a * data[i]
			}
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			if data[i] < 0 {
				data[i] = alpha * data[i]
			}
		}
	default:
		panic("gorgonia.Tensor.LeakyReLU: unsupported data type")
	}

	return target
}

// ELU applies ELU activation.
func (t Tensor) ELU(dst types.Tensor, alpha float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		a := float32(alpha)
		for i := range data {
			if data[i] < 0 {
				data[i] = a * (float32(math.Exp(float64(data[i]))) - 1)
			}
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			if data[i] < 0 {
				data[i] = alpha * (math.Exp(data[i]) - 1)
			}
		}
	default:
		panic("gorgonia.Tensor.ELU: unsupported data type")
	}

	return target
}

// Softplus applies softplus activation: log(1 + exp(x)).
func (t Tensor) Softplus(dst types.Tensor) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			data[i] = float32(math.Log(1.0 + math.Exp(float64(data[i]))))
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] = math.Log(1.0 + math.Exp(data[i]))
		}
	default:
		panic("gorgonia.Tensor.Softplus: unsupported data type")
	}

	return target
}

// Swish applies Swish activation: x * sigmoid(x).
func (t Tensor) Swish(dst types.Tensor) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			sigmoid := float32(1.0 / (1.0 + math.Exp(-float64(data[i]))))
			data[i] = data[i] * sigmoid
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			sigmoid := 1.0 / (1.0 + math.Exp(-data[i]))
			data[i] = data[i] * sigmoid
		}
	default:
		panic("gorgonia.Tensor.Swish: unsupported data type")
	}

	return target
}

// GELU applies GELU activation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).
func (t Tensor) GELU(dst types.Tensor) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		target = t.Clone().(Tensor)
	}

	const sqrt2OverPi = 0.7978845608028654 // sqrt(2/pi)
	const coeff = 0.044715

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		for i := range data {
			x := float64(data[i])
			inner := sqrt2OverPi * (x + coeff*x*x*x)
			data[i] = float32(0.5 * x * (1.0 + math.Tanh(inner)))
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			x := data[i]
			inner := sqrt2OverPi * (x + coeff*x*x*x)
			data[i] = 0.5 * x * (1.0 + math.Tanh(inner))
		}
	default:
		panic("gorgonia.Tensor.GELU: unsupported data type")
	}

	return target
}

// ReLUGrad computes the ReLU gradient.
func (t Tensor) ReLUGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	panic("gorgonia.Tensor.ReLUGrad: not implemented")
}

// SigmoidGrad computes the sigmoid gradient.
func (t Tensor) SigmoidGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	panic("gorgonia.Tensor.SigmoidGrad: not implemented")
}

// TanhGrad computes the tanh gradient.
func (t Tensor) TanhGrad(dst types.Tensor, gradOutput types.Tensor) types.Tensor {
	panic("gorgonia.Tensor.TanhGrad: not implemented")
}

// SoftmaxGrad computes the softmax gradient.
func (t Tensor) SoftmaxGrad(dst types.Tensor, gradOutput types.Tensor, dim int) types.Tensor {
	panic("gorgonia.Tensor.SoftmaxGrad: not implemented")
}
