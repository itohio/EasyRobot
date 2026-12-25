// Element-wise unary functions: square, square root, exp, log, power, abs, sign, trigonometry and negation.

package gorgonia

import (
	"math"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"gorgonia.org/tensor"
)

// Square computes element-wise square.
func (t Tensor) Square(dst types.Tensor) types.Tensor {
	return t.Pow(dst, 2.0)
}

// Sqrt computes element-wise square root.
func (t Tensor) Sqrt(dst types.Tensor) types.Tensor {
	result, err := tensor.Sqrt(&t.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Exp computes element-wise exponential.
func (t Tensor) Exp(dst types.Tensor) types.Tensor {
	result, err := tensor.Exp(&t.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Log computes element-wise natural logarithm.
func (t Tensor) Log(dst types.Tensor) types.Tensor {
	result, err := tensor.Log(&t.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Pow computes element-wise power.
func (t Tensor) Pow(dst types.Tensor, power float64) types.Tensor {
	result, err := tensor.Pow(&t.dense, power)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Abs computes element-wise absolute value.
func (t Tensor) Abs(dst types.Tensor) types.Tensor {
	result, err := tensor.Abs(&t.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Sign computes element-wise sign.
func (t Tensor) Sign(dst types.Tensor) types.Tensor {
	result, err := tensor.Sign(&t.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Cos computes element-wise cosine.
func (t Tensor) Cos(dst types.Tensor) types.Tensor {
	// Implement using direct data access since gorgonia might not have Cos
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
			data[i] = float32(math.Cos(float64(data[i])))
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] = math.Cos(data[i])
		}
	default:
		panic("gorgonia.Tensor.Cos: unsupported data type")
	}

	return target
}

// Sin computes element-wise sine.
func (t Tensor) Sin(dst types.Tensor) types.Tensor {
	// Implement using direct data access since gorgonia might not have Sin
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
			data[i] = float32(math.Sin(float64(data[i])))
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] = math.Sin(data[i])
		}
	default:
		panic("gorgonia.Tensor.Sin: unsupported data type")
	}

	return target
}

// Negative computes element-wise negation.
func (t Tensor) Negative(dst types.Tensor) types.Tensor {
	result, err := tensor.Neg(&t.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}
