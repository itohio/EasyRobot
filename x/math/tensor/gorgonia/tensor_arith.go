// Element-wise arithmetic with tensors and scalars.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"gorgonia.org/tensor"
)

// Add performs element-wise addition.
func (t Tensor) Add(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Add(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Subtract performs element-wise subtraction.
func (t Tensor) Subtract(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Sub(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Multiply performs element-wise multiplication.
func (t Tensor) Multiply(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Mul(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Divide performs element-wise division.
func (t Tensor) Divide(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Div(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// ScalarMul multiplies the tensor by a scalar.
func (t Tensor) ScalarMul(dst types.Tensor, scalar float64) types.Tensor {
	return t.MulScalar(dst, scalar)
}

// AddScalar adds a scalar value to all elements.
func (t Tensor) AddScalar(dst types.Tensor, scalar float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		// Clone to avoid modifying original
		target = t.Clone().(Tensor)
	}

	// Handle scalar tensors (rank 0) separately
	if target.Rank() == 0 {
		val := target.At(0) + scalar
		target.SetAt(val, 0)
		return target
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		s := float32(scalar)
		for i := range data {
			data[i] += s
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] += scalar
		}
	default:
		panic("gorgonia.Tensor.AddScalar: unsupported data type")
	}

	return target
}

// SubScalar subtracts a scalar value from all elements.
func (t Tensor) SubScalar(dst types.Tensor, scalar float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		// Clone to avoid modifying original
		target = t.Clone().(Tensor)
	}

	// Handle scalar tensors (rank 0) separately
	if target.Rank() == 0 {
		val := target.At(0) - scalar
		target.SetAt(val, 0)
		return target
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		s := float32(scalar)
		for i := range data {
			data[i] -= s
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] -= scalar
		}
	default:
		panic("gorgonia.Tensor.SubScalar: unsupported data type")
	}

	return target
}

// MulScalar multiplies all elements by a scalar.
func (t Tensor) MulScalar(dst types.Tensor, scalar float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		// Clone to avoid modifying original
		target = t.Clone().(Tensor)
	}

	// Handle scalar tensors (rank 0) separately
	if target.Rank() == 0 {
		val := target.At(0) * scalar
		target.SetAt(val, 0)
		return target
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		s := float32(scalar)
		for i := range data {
			data[i] *= s
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] *= scalar
		}
	default:
		panic("gorgonia.Tensor.MulScalar: unsupported data type")
	}

	return target
}

// DivScalar divides all elements by a scalar.
func (t Tensor) DivScalar(dst types.Tensor, scalar float64) types.Tensor {
	target := t
	if dst != nil {
		target = dst.(Tensor).Copy(t).(Tensor)
	} else {
		// Clone to avoid modifying original
		target = t.Clone().(Tensor)
	}

	// Handle scalar tensors (rank 0) separately
	if target.Rank() == 0 {
		val := target.At(0) / scalar
		target.SetAt(val, 0)
		return target
	}

	switch target.DataType() {
	case types.FP32:
		data := target.dense.Data().([]float32)
		s := float32(scalar)
		for i := range data {
			data[i] /= s
		}
	case types.FP64:
		data := target.dense.Data().([]float64)
		for i := range data {
			data[i] /= scalar
		}
	default:
		panic("gorgonia.Tensor.DivScalar: unsupported data type")
	}

	return target
}
