// Comparisons with tensors and scalars, and Where.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"gorgonia.org/tensor"
)

// Equal returns a tensor with 1.0 where t == other, 0.0 otherwise.
func (t Tensor) Equal(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.ElEq(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Greater returns a tensor with 1.0 where t > other, 0.0 otherwise.
func (t Tensor) Greater(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Gt(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// Less returns a tensor with 1.0 where t < other, 0.0 otherwise.
func (t Tensor) Less(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Lt(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// NotEqual returns a tensor with 1.0 where t != other, 0.0 otherwise.
func (t Tensor) NotEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.ElNe(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// GreaterEqual returns a tensor with 1.0 where t >= other, 0.0 otherwise.
func (t Tensor) GreaterEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Gte(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// LessEqual returns a tensor with 1.0 where t <= other, 0.0 otherwise.
func (t Tensor) LessEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.Lte(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// EqualScalar returns a tensor with 1.0 where t == scalar, 0.0 otherwise.
func (t Tensor) EqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panic("gorgonia.Tensor.EqualScalar: not implemented")
}

// NotEqualScalar returns a tensor with 1.0 where t != scalar, 0.0 otherwise.
func (t Tensor) NotEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panic("gorgonia.Tensor.NotEqualScalar: not implemented")
}

// GreaterScalar returns a tensor with 1.0 where t > scalar, 0.0 otherwise.
func (t Tensor) GreaterScalar(dst types.Tensor, scalar float64) types.Tensor {
	panic("gorgonia.Tensor.GreaterScalar: not implemented")
}

// LessScalar returns a tensor with 1.0 where t < scalar, 0.0 otherwise.
func (t Tensor) LessScalar(dst types.Tensor, scalar float64) types.Tensor {
	panic("gorgonia.Tensor.LessScalar: not implemented")
}

// GreaterEqualScalar returns a tensor with 1.0 where t >= scalar, 0.0 otherwise.
func (t Tensor) GreaterEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panic("gorgonia.Tensor.GreaterEqualScalar: not implemented")
}

// LessEqualScalar returns a tensor with 1.0 where t <= scalar, 0.0 otherwise.
func (t Tensor) LessEqualScalar(dst types.Tensor, scalar float64) types.Tensor {
	panic("gorgonia.Tensor.LessEqualScalar: not implemented")
}

// Where performs element-wise selection.
func (t Tensor) Where(dst types.Tensor, condition, a, b types.Tensor) types.Tensor {
	panic("gorgonia.Tensor.Where: not implemented")
}
