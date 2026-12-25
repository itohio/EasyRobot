// Linear algebra and vector operations: matrix products, dot, norms, AddScaled and ScatterAdd.

package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"gorgonia.org/tensor"
)

// MatMul performs matrix multiplication.
func (t Tensor) MatMul(dst types.Tensor, other types.Tensor) types.Tensor {
	gOther := other.(Tensor)
	result, err := tensor.MatMul(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	resultTensor := Tensor{dense: *result.(*tensor.Dense)}
	if dst != nil {
		return dst.(Tensor).Copy(resultTensor)
	}
	return resultTensor
}

// MatMulTransposed performs matrix multiplication with optional transposition.
func (t Tensor) MatMulTransposed(dst types.Tensor, other types.Tensor, transposeA, transposeB bool) types.Tensor {
	panic("gorgonia.Tensor.MatMulTransposed: not implemented")
}

// MatVecMulTransposed performs matrix-vector multiplication with scaling.
func (t Tensor) MatVecMulTransposed(dst types.Tensor, matrix, vector types.Tensor, alpha, beta float64) types.Tensor {
	panic("gorgonia.Tensor.MatVecMulTransposed: not implemented")
}

// Dot computes dot product or Frobenius inner product.
func (t Tensor) Dot(other types.Tensor) float64 {
	gOther := other.(Tensor)
	result, err := tensor.Inner(&t.dense, &gOther.dense)
	if err != nil {
		panic(err)
	}

	// Extract scalar value
	val, err := result.(*tensor.Dense).At(0)
	if err != nil {
		panic(err)
	}

	switch v := val.(type) {
	case float32:
		return float64(v)
	case float64:
		return v
	default:
		panic("gorgonia.Tensor.Dot: unsupported result type")
	}
}

// Tensordot is an alias for Dot.
func (t Tensor) Tensordot(other types.Tensor) float64 {
	return t.Dot(other)
}

// Norm computes vector/matrix norm.
func (t Tensor) Norm(ord int) float64 {
	panic("gorgonia.Tensor.Norm: not implemented")
}

// L2Normalize performs L2 normalization along the specified dimension.
func (t Tensor) L2Normalize(dst types.Tensor, dim int) types.Tensor {
	panic("gorgonia.Tensor.L2Normalize: not implemented")
}

// Normalize is an alias for L2Normalize.
func (t Tensor) Normalize(dst types.Tensor, dim int) types.Tensor {
	return t.L2Normalize(dst, dim)
}

// AddScaled computes dst = t + alpha * other.
func (t Tensor) AddScaled(dst types.Tensor, other types.Tensor, alpha float64) types.Tensor {
	panic("gorgonia.Tensor.AddScaled: not implemented")
}

// ScatterAdd adds values to destination tensor at positions specified by indices.
func (t Tensor) ScatterAdd(dst, index, value types.Tensor) types.Tensor {
	panic("gorgonia.Tensor.ScatterAdd: not implemented")
}
