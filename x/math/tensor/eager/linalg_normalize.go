// Normalisation: L2Normalize, Normalize and their vector and matrix helpers.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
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
		rank := shape.Rank()
		if rank != 1 && rank != 2 {
			panic(fmt.Sprintf("tensor.L2Normalize: unsupported tensor shape %v (use 1D or 2D)", shape))
		}
		if rank == 2 && (dim < 0 || dim >= rank) {
			panic(fmt.Sprintf("tensor.L2Normalize: dimension %d out of range for shape %v", dim, shape))
		}

		if IsNil(dst) {
			result := t.Clone()
			l2NormalizeInPlace(types.GetTensorData[[]float32](result), shape, dim)
			return result
		}

		if !shape.Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.L2Normalize: destination shape mismatch: expected %v, got %v", shape, dst.Shape()))
		}

		if dst.IsContiguous() {
			// t is copied into dst and normalized there: no temporary tensor. The copy tolerates dst sharing t's buffer,
			// and every row or column is read whole before it is scaled.
			n := t.Size()
			dstData := types.GetTensorData[[]float32](dst)[:n]
			copy(dstData, t.float32Data()[:n])
			l2NormalizeInPlace(dstData, shape, dim)
			return dst
		}

		// A strided dst is written through its strides, from a normalized copy of t.
		result := t.Clone()
		resultData := types.GetTensorData[[]float32](result)
		l2NormalizeInPlace(resultData, shape, dim)
		dstData := types.GetTensorData[[]float32](dst)
		types1.CopyStridedShaped[float32](dstData, resultData, shape.ToSlice(), dst.Strides(nil), result.Strides(nil))
		return dst
	default:
		panic(fmt.Sprintf("tensor.L2Normalize: unsupported data type: %T", t.Data()))
	}
}

// Normalize is an alias for L2Normalize (matches TensorFlow naming).
func (t Tensor) Normalize(dst types.Tensor, dim int) types.Tensor {
	return t.L2Normalize(dst, dim)
}

// l2NormalizeInPlace scales the elements of data, a contiguous vector (shape of rank 1) or matrix (rank 2) of shape, to
// unit L2 norm: the whole vector, or, for a matrix, each row (dim 0) or each column (dim 1). A zero vector is left alone.
// It allocates nothing: a column is read through its stride.
func l2NormalizeInPlace(data []float32, shape shape.Shape, dim int) {
	if shape.Rank() == 1 {
		n := shape[0]
		norm := fp32.Nrm2(data, 1, n)
		if norm > 0 {
			fp32.Scal(data, 1, n, 1.0/norm)
		}
		return
	}

	M, N := shape[0], shape[1]
	if dim == 0 {
		// Normalize along rows (each row becomes unit vector)
		for i := 0; i < M; i++ {
			rowData := data[i*N : (i+1)*N]
			norm := fp32.Nrm2(rowData, 1, N)
			if norm > 0 {
				fp32.Scal(rowData, 1, N, 1.0/norm)
			}
		}
		return
	}
	// Normalize along columns (each column becomes unit vector)
	for j := 0; j < N; j++ {
		norm := fp32.Nrm2(data[j:], N, M)
		if norm > 0 {
			scale := 1.0 / norm
			for i := 0; i < M; i++ {
				data[i*N+j] *= scale
			}
		}
	}
}
