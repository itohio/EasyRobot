// Dot products and norms: Dot, Tensordot, Norm and their strided helpers.

package eager

import (
	"fmt"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// Dot computes dot product (vector) or Frobenius inner product (matrix).
// For vectors: dot product of two 1D tensors.
// For matrices: Frobenius inner product (sum of element-wise products).
// Uses fp32 primitive.Dot for vector case.
// Returns float64 result converted from internal float32 computation.
func (t Tensor) Dot(other types.Tensor) float64 {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return 0
	}

	tShape := t.Shape()
	otherShape := other.Shape()

	switch t.Data().(type) {
	case []float32:
		// Vector dot product: both are 1D and same size
		if len(tShape) == 1 && len(otherShape) == 1 {
			if tShape[0] != otherShape[0] {
				panic(fmt.Sprintf("tensor.Dot: vector size mismatch: %d vs %d", tShape[0], otherShape[0]))
			}

			tData := types.GetTensorData[[]float32](t)
			otherData := types.GetTensorData[[]float32](other)
			if t.IsContiguous() && other.IsContiguous() {
				return float64(fp32.Dot(tData, otherData, 1, 1, tShape[0]))
			}

			// Strided case
			return t.dotStrided(other, tShape[0])
		}

		// Matrix Frobenius inner product: sum of all element-wise products
		if !t.Shape().Equal(other.Shape()) {
			panic(fmt.Sprintf("tensor.Dot: shape mismatch for Frobenius product: %v vs %v", tShape, otherShape))
		}

		// Flatten and compute dot product: strided tensors are walked in order, as contiguous copies
		return t.contiguous().dotFrobenius(contiguousCopy(other))
	default:
		panic(fmt.Sprintf("tensor.Dot: unsupported data type: %T", t.Data()))
	}
}

// Tensordot is an alias for Dot (matches TensorFlow naming: tf.tensordot).
func (t Tensor) Tensordot(other types.Tensor) float64 {
	return t.Dot(other)
}

// dotStrided computes dot product for strided vectors
func (t Tensor) dotStrided(other types.Tensor, n int) float64 {
	// Use Strides(nil) for read-only operations - returns stored strides directly without copy
	tStrides := t.Strides(nil)
	otherStrides := other.Strides(nil)

	var sum float32
	tData := types.GetTensorData[[]float32](t)
	otherData := types.GetTensorData[[]float32](other)
	for i := 0; i < n; i++ {
		tIdx := i * tStrides[0]
		otherIdx := i * otherStrides[0]
		sum += tData[tIdx] * otherData[otherIdx]
	}
	return float64(sum)
}

// dotFrobenius computes Frobenius inner product (sum of element-wise products)
func (t Tensor) dotFrobenius(other types.Tensor) float64 {
	var sum float32
	size := t.Size()
	tData := types.GetTensorData[[]float32](t)
	otherData := types.GetTensorData[[]float32](other)
	for i := 0; i < size; i++ {
		sum += tData[i] * otherData[i]
	}
	return float64(sum)
}

// Norm computes vector or matrix norm.
// ord: 0 = L1 norm (|x|_1), 1 = L2 norm (|x|_2), 2 = Frobenius norm for matrices
// Uses fp32 primitive.Nrm2 for L2 norm, fp32 primitive.Asum for L1 norm.
// Returns float64 result converted from internal float32 computation.
func (t Tensor) Norm(ord int) float64 {
	if t.shape == nil {
		return 0
	}

	switch t.Data().(type) {
	case []float32:
		switch ord {
		case 0:
			// L1 norm
			if t.IsContiguous() {
				tData := types.GetTensorData[[]float32](t)
				return float64(fp32.Asum(tData, 1, t.Size()))
			}
			return t.norm1Strided()

		case 1:
			// L2 norm (Euclidean norm)
			if t.IsContiguous() {
				tData := types.GetTensorData[[]float32](t)
				return float64(fp32.Nrm2(tData, 1, t.Size()))
			}
			return t.norm2Strided()

		case 2:
			// Frobenius norm for matrices (same as L2 norm on flattened matrix)
			if t.IsContiguous() {
				tData := types.GetTensorData[[]float32](t)
				return float64(fp32.Nrm2(tData, 1, t.Size()))
			}
			return t.norm2Strided()

		default:
			panic(fmt.Sprintf("tensor.Norm: unsupported order %d (use 0=L1, 1=L2, 2=Frobenius)", ord))
		}
	default:
		panic(fmt.Sprintf("tensor.Norm: unsupported data type: %T", t.Data()))
	}
}

// norm1Strided computes L1 norm for strided tensor
func (t Tensor) norm1Strided() float64 {
	var sum float64
	// Use Strides(nil) for read-only operations - returns stored strides directly without copy
	strides := t.Strides(nil)
	indices := make([]int, t.shape.Rank())
	t.norm1StridedRecursive(&sum, indices, strides, 0)
	return sum
}

func (t Tensor) norm1StridedRecursive(sum *float64, indices []int, strides []int, dim int) {
	if dim == t.shape.Rank() {
		idx := t.elementIndex(indices, strides)
		tData := types.GetTensorData[[]float32](t)
		val := tData[idx]
		if val < 0 {
			*sum -= float64(val)
		} else {
			*sum += float64(val)
		}
		return
	}

	for i := 0; i < t.shape[dim]; i++ {
		indices[dim] = i
		t.norm1StridedRecursive(sum, indices, strides, dim+1)
	}
}

// norm2Strided computes L2 norm for strided tensor
func (t Tensor) norm2Strided() float64 {
	var sumSq float64
	// Use Strides(nil) for read-only operations - returns stored strides directly without copy
	strides := t.Strides(nil)
	indices := make([]int, t.shape.Rank())
	t.norm2StridedRecursive(&sumSq, indices, strides, 0)
	// Note: Need sqrt for L2 norm, but primitive.Nrm2 does that
	// For now, compute manually
	if sumSq == 0 {
		return 0
	}
	// Use simple sqrt approximation or call Nrm2 on flattened
	// For now, let's use the sum of squares and take sqrt
	// Better: use primitive.Nrm2 on a flattened view if possible
	return t.norm2StridedCompute(float32(sumSq))
}

func (t Tensor) norm2StridedCompute(sumSq float32) float64 {
	// Compute sqrt using primitive approach - for now use approximation
	// Actually, we can flatten and use Nrm2 if size is reasonable
	size := t.Size()
	if size > 0 {
		// For large tensors, compute properly
		// Use iterative sqrt approximation
		return t.sqrtApprox(sumSq)
	}
	return 0
}

func (t Tensor) sqrtApprox(x float32) float64 {
	// Use math32.Sqrt for square root computation
	if x <= 0 {
		return 0
	}
	return float64(math32.Sqrt(x))
}

func (t Tensor) norm2StridedRecursive(sum *float64, indices []int, strides []int, dim int) {
	if dim == t.shape.Rank() {
		idx := t.elementIndex(indices, strides)
		tData := types.GetTensorData[[]float32](t)
		val := tData[idx]
		*sum += float64(val * val)
		return
	}

	for i := 0; i < t.shape[dim]; i++ {
		indices[dim] = i
		t.norm2StridedRecursive(sum, indices, strides, dim+1)
	}
}
