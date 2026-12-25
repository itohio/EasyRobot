// Normalisation: L2Normalize, Normalize and their vector and matrix helpers.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
)

// L2Normalize performs L2 normalization along the specified dimension (matches tf.nn.l2_normalize).
// For vectors (1D): normalizes the entire vector
// For matrices (2D): normalizes along specified dimension (0=rows, 1=columns)
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) L2Normalize(dst types.Tensor, dim int) types.Tensor {
	if t.shape == nil {
		return nil
	}

	shape := t.Shape()

	switch t.Data().(type) {
	case []float32:
		if !t.IsContiguous() {
			// The helpers below index the buffer linearly: normalize a contiguous copy of a strided operand
			contiguous := New(t.DataType(), shape)
			contiguous.Copy(t)
			return contiguous.L2Normalize(dst, dim)
		}
		var result types.Tensor
		if shape.Rank() == 1 {
			// Vector normalization
			result = t.normalizeVector()
		} else if shape.Rank() == 2 {
			// Matrix normalization along dimension
			result = t.normalizeMatrixDim(dim)
		} else {
			panic(fmt.Sprintf("tensor.L2Normalize: unsupported tensor shape %v (use 1D or 2D)", shape))
		}

		if result == nil {
			return nil
		}

		if IsNil(dst) {
			return result
		}

		if !result.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.L2Normalize: destination shape mismatch: expected %v, got %v", result.Shape(), dst.Shape()))
		}

		// Copy result to dst using generics
		resultData := types.GetTensorData[[]float32](result)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := result.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		resultStrides := result.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, resultData, shapeSlice, dstStrides, resultStrides)
		return dst
	default:
		panic(fmt.Sprintf("tensor.L2Normalize: unsupported data type: %T", t.Data()))
	}
}

// Normalize is an alias for L2Normalize (matches TensorFlow naming).
func (t Tensor) Normalize(dst types.Tensor, dim int) types.Tensor {
	return t.L2Normalize(dst, dim)
}

// normalizeVector normalizes a 1D vector
func (t Tensor) normalizeVector() types.Tensor {
	result := t.Clone()

	if !result.IsContiguous() {
		// Handle strided case
		norm := result.Norm(1) // L2 norm
		if norm > 0 {
			scale := 1.0 / norm
			result.ScalarMul(result, scale)
		}
		return result
	}

	// Use fp32 operations
	resultData := types.GetTensorData[[]float32](result)
	norm := fp32.Nrm2(resultData, 1, result.Size())
	if norm > 0 {
		fp32.Scal(resultData, 1, result.Size(), 1.0/norm)
	}

	return result
}

// normalizeMatrixDim normalizes a matrix along specified dimension
func (t Tensor) normalizeMatrixDim(dim int) types.Tensor {
	shape := t.Shape()
	if dim < 0 || dim >= shape.Rank() {
		panic(fmt.Sprintf("tensor.L2Normalize: dimension %d out of range for shape %v", dim, shape))
	}

	result := t.Clone()

	M, N := shape[0], shape[1]
	resultData := types.GetTensorData[[]float32](result)

	if dim == 0 {
		// Normalize along rows (each row becomes unit vector)
		for i := 0; i < M; i++ {
			rowData := resultData[i*N : (i+1)*N]
			norm := fp32.Nrm2(rowData, 1, N)
			if norm > 0 {
				fp32.Scal(rowData, 1, N, 1.0/norm)
			}
		}
	} else if dim == 1 {
		// Normalize along columns (each column becomes unit vector)
		for j := 0; j < N; j++ {
			// Extract column (stride access)
			colData := make([]float32, M)
			for i := 0; i < M; i++ {
				colData[i] = resultData[i*N+j]
			}
			norm := fp32.Nrm2(colData, 1, M)
			if norm > 0 {
				scale := 1.0 / norm
				for i := 0; i < M; i++ {
					resultData[i*N+j] *= scale
				}
			}
		}
	}

	return result
}
