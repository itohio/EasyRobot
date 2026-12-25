package gocv

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// Sum is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Sum".
func (t Tensor) Sum(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("Sum")
	return nil
}

// ReduceSum is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ReduceSum".
func (t Tensor) ReduceSum(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("ReduceSum")
	return nil
}

// Mean is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Mean".
func (t Tensor) Mean(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("Mean")
	return nil
}

// ReduceMean is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ReduceMean".
func (t Tensor) ReduceMean(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("ReduceMean")
	return nil
}

// Max is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Max".
func (t Tensor) Max(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("Max")
	return nil
}

// ReduceMax is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ReduceMax".
func (t Tensor) ReduceMax(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("ReduceMax")
	return nil
}

// Min is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Min".
func (t Tensor) Min(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("Min")
	return nil
}

// ReduceMin is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ReduceMin".
func (t Tensor) ReduceMin(dst types.Tensor, dims []int) types.Tensor {
	panicUnsupported("ReduceMin")
	return nil
}

// ArgMax is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ArgMax".
func (t Tensor) ArgMax(dst types.Tensor, dim int) types.Tensor {
	panicUnsupported("ArgMax")
	return nil
}

// ArgMin is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ArgMin".
func (t Tensor) ArgMin(dst types.Tensor, dim int) types.Tensor {
	panicUnsupported("ArgMin")
	return nil
}

// MatMul is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "MatMul".
func (t Tensor) MatMul(dst types.Tensor, other types.Tensor) types.Tensor {
	panicUnsupported("MatMul")
	return nil
}

// MatMulTransposed is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "MatMulTransposed".
func (t Tensor) MatMulTransposed(dst types.Tensor, other types.Tensor, transposeA, transposeB bool) types.Tensor {
	panicUnsupported("MatMulTransposed")
	return nil
}

// MatVecMulTransposed is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that
// names the operation "MatVecMulTransposed".
func (t Tensor) MatVecMulTransposed(dst types.Tensor, matrix, vector types.Tensor, alpha, beta float64) types.Tensor {
	panicUnsupported("MatVecMulTransposed")
	return nil
}

// Dot is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Dot".
func (t Tensor) Dot(other types.Tensor) float64 {
	panicUnsupported("Dot")
	return 0
}

// Tensordot is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Tensordot".
func (t Tensor) Tensordot(other types.Tensor) float64 {
	panicUnsupported("Tensordot")
	return 0
}

// Norm is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the operation
// "Norm".
func (t Tensor) Norm(ord int) float64 {
	panicUnsupported("Norm")
	return 0
}

// L2Normalize is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "L2Normalize".
func (t Tensor) L2Normalize(dst types.Tensor, dim int) types.Tensor {
	panicUnsupported("L2Normalize")
	return nil
}

// Normalize is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Normalize".
func (t Tensor) Normalize(dst types.Tensor, dim int) types.Tensor {
	panicUnsupported("Normalize")
	return nil
}

// AddScaled is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "AddScaled".
func (t Tensor) AddScaled(dst types.Tensor, other types.Tensor, alpha float64) types.Tensor {
	panicUnsupported("AddScaled")
	return nil
}

// ScatterAdd is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "ScatterAdd".
func (t Tensor) ScatterAdd(dst types.Tensor, index, value types.Tensor) types.Tensor {
	panicUnsupported("ScatterAdd")
	return nil
}
