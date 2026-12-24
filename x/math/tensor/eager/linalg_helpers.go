package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// MatVecMulTransposed performs matrix-vector multiplication with matrix transposed: y = alpha*A^T*x + beta*y
// matrix: [M, N] tensor (will be transposed)
// vector: [M] tensor (input vector)
// result: [N] tensor (output vector)
// Uses fp32 primitive.Gemv_T internally.
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) MatVecMulTransposed(dst types.Tensor, matrix types.Tensor, vector types.Tensor, alpha, beta float64) types.Tensor {
	if t.shape == nil || matrix == nil || matrix.Shape() == nil || vector == nil || vector.Shape() == nil {
		return nil
	}

	matrixShape := matrix.Shape()
	vectorShape := vector.Shape()

	// Validate shapes
	if len(matrixShape) != 2 {
		panic(fmt.Sprintf("tensor.MatVecMulTransposed: matrix must be 2D, got %v", matrixShape))
	}
	if len(vectorShape) != 1 {
		panic(fmt.Sprintf("tensor.MatVecMulTransposed: vector must be 1D, got %v", vectorShape))
	}
	if matrixShape[0] != vectorShape[0] {
		panic(fmt.Sprintf("tensor.MatVecMulTransposed: matrix rows (%d) must match vector length (%d)", matrixShape[0], vectorShape[0]))
	}

	M, N := matrixShape[0], matrixShape[1]

	// Determine result tensor
	var result types.Tensor
	if IsNil(dst) {
		// Create new result tensor
		result = New(t.DataType(), shape.NewShape(N))
	} else {
		// Validate dst shape
		dstShape := dst.Shape()
		if len(dstShape) != 1 || dstShape[0] != N {
			panic(fmt.Sprintf("tensor.MatVecMulTransposed: destination shape mismatch: expected [%d], got %v", N, dstShape))
		}
		result = dst
	}

	switch t.Data().(type) {
	case []float32:
		// Leading dimension of matrix (row-major: number of columns)
		ldA := N

		// Use primitive.Gemv_T
		alpha32 := float32(alpha)
		beta32 := float32(beta)
		matrixData := types.GetTensorData[[]float32](matrix)
		vectorData := types.GetTensorData[[]float32](vector)
		resultData := types.GetTensorData[[]float32](result)
		fp32.Gemv_T(
			resultData, // y (output)
			matrixData, // A (matrix)
			vectorData, // x (vector)
			ldA, M, N,  // leading dimension, rows, cols
			alpha32, beta32, // scaling factors
		)
	default:
		panic(fmt.Sprintf("tensor.MatVecMulTransposed: unsupported data type: %T", t.Data()))
	}

	return result
}

// MatMulTransposed performs matrix multiplication with optional transposition.
// If transposeA is true: uses Gemm_TN (A^T @ B)
// If transposeB is true: uses Gemm_NT (A @ B^T)
// If both are false: uses Gemm_NN (A @ B)
// If both are true: uses Gemm_TT (A^T @ B^T)
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) MatMulTransposed(dst types.Tensor, other types.Tensor, transposeA, transposeB bool) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	tShape := t.Shape()
	otherShape := other.Shape()

	if len(tShape) < 2 || len(otherShape) < 2 {
		panic(fmt.Sprintf("tensor.MatMulTransposed: tensors must be at least 2D, got %v × %v", tShape, otherShape))
	}

	M, N, K1 := matMulDims(tShape, otherShape, transposeA, transposeB)
	resultShape := matMulResultShape(tShape, M, N)

	// Calculate leading dimensions
	ldA := tShape[len(tShape)-1]         // columns of A (or rows if transposed)
	ldB := otherShape[len(otherShape)-1] // columns of B (or rows if transposed)
	ldC := N                             // columns of result

	// Calculate output size
	outputSize := 1
	for _, d := range resultShape {
		outputSize *= d
	}

	// Prepare result tensor - try to use dst directly if it's an eager tensor and shape matches
	var result Tensor
	usedDst := false
	if dst != nil {
		dstShape := dst.Shape()
		// Check if dst has correct shape
		if len(dstShape) == len(resultShape) {
			match := true
			for i := range dstShape {
				if dstShape[i] != resultShape[i] {
					match = false
					break
				}
			}
			if match {
				// Try to use dst directly if it's an eager tensor
				if dstTensor, ok := dst.(Tensor); ok {
					result = dstTensor
					usedDst = true
				} else {
					// Not an eager tensor, need to create new and copy
					result = New(t.DataType(), shape.NewShape(resultShape...))
				}
			} else {
				result = New(t.DataType(), shape.NewShape(resultShape...))
			}
		} else {
			result = New(t.DataType(), shape.NewShape(resultShape...))
		}
	} else {
		result = New(t.DataType(), shape.NewShape(resultShape...))
	}

	switch t.Data().(type) {
	case []float32:
		// Handle 2D case
		tData := types.GetTensorData[[]float32](t)
		otherData := types.GetTensorData[[]float32](other)
		resultData := types.GetTensorData[[]float32](result)

		if len(tShape) == 2 && len(otherShape) == 2 {
			switch {
			case !transposeA && !transposeB:
				// Gemm_NN: C = A @ B
				fp32.Gemm_NN(
					resultData, tData, otherData,
					ldC, ldA, ldB,
					M, N, K1,
					1.0, 0.0,
				)
			case !transposeA && transposeB:
				// Gemm_NT: C = A @ B^T
				fp32.Gemm_NT(
					resultData, tData, otherData,
					ldC, ldA, ldB,
					M, N, K1,
					1.0, 0.0,
				)
			case transposeA && !transposeB:
				// Gemm_TN: C = A^T @ B
				fp32.Gemm_TN(
					resultData, tData, otherData,
					ldC, ldA, ldB,
					M, N, K1,
					1.0, 0.0,
				)
			case transposeA && transposeB:
				// Gemm_TT: C = A^T @ B^T
				fp32.Gemm_TT(
					resultData, tData, otherData,
					ldC, ldA, ldB,
					M, N, K1,
					1.0, 0.0,
				)
			}
			// If dst was provided and we used it directly, return it
			// Otherwise, if dst was provided but we created a new tensor, copy result to dst
			if dst != nil {
				if usedDst {
					return dst
				}
				// Need to copy result to dst
				resultData := types.GetTensorData[[]float32](result)
				dstData := types.GetTensorData[[]float32](dst)
				shapeSlice := result.Shape().ToSlice()
				// Use Strides(nil) for read-only operations - returns stored strides directly without copy
				dstStrides := dst.Strides(nil)
				resultStrides := result.Strides(nil)
				types1.CopyStridedShaped[float32](dstData, resultData, shapeSlice, dstStrides, resultStrides)
				return dst
			}
			return result
		}

		// Handle batched case (simplified - can be enhanced later)
		// For now, handle same batch size case
		if len(tShape) == len(otherShape) {
			batchSize := 1
			for i := 0; i < len(tShape)-2; i++ {
				if tShape[i] != otherShape[i] {
					panic(fmt.Sprintf("tensor.MatMulTransposed: batch dimension mismatch: %v vs %v", tShape, otherShape))
				}
				batchSize *= tShape[i]
			}

			tStride := M * K1
			otherStride := K1 * N
			resultStride := M * N

			// Use dst directly if it was provided and matches shape (for batched case)
			if !usedDst && dst != nil {
				if dstTensor, ok := dst.(Tensor); ok {
					dstShape := dstTensor.Shape()
					if len(dstShape) == len(resultShape) {
						match := true
						for i := range dstShape {
							if dstShape[i] != resultShape[i] {
								match = false
								break
							}
						}
						if match {
							result = dstTensor
							usedDst = true
						}
					}
				}
			}
			tData := types.GetTensorData[[]float32](t)
			otherData := types.GetTensorData[[]float32](other)
			resultData := types.GetTensorData[[]float32](result)

			for b := 0; b < batchSize; b++ {
				tOffset := b * tStride
				otherOffset := b * otherStride
				resultOffset := b * resultStride

				switch {
				case !transposeA && !transposeB:
					fp32.Gemm_NN(
						resultData[resultOffset:],
						tData[tOffset:],
						otherData[otherOffset:],
						ldC, ldA, ldB,
						M, N, K1,
						1.0, 0.0,
					)
				case !transposeA && transposeB:
					fp32.Gemm_NT(
						resultData[resultOffset:],
						tData[tOffset:],
						otherData[otherOffset:],
						ldC, ldA, ldB,
						M, N, K1,
						1.0, 0.0,
					)
				case transposeA && !transposeB:
					fp32.Gemm_TN(
						resultData[resultOffset:],
						tData[tOffset:],
						otherData[otherOffset:],
						ldC, ldA, ldB,
						M, N, K1,
						1.0, 0.0,
					)
				case transposeA && transposeB:
					fp32.Gemm_TT(
						resultData[resultOffset:],
						tData[tOffset:],
						otherData[otherOffset:],
						ldC, ldA, ldB,
						M, N, K1,
						1.0, 0.0,
					)
				}
			}
			// If dst was provided and we used it directly, return it
			// Otherwise, if dst was provided but we created a new tensor, copy result to dst
			if dst != nil {
				if usedDst {
					return dst
				}
				// Need to copy result to dst
				resultData := types.GetTensorData[[]float32](result)
				dstData := types.GetTensorData[[]float32](dst)
				shapeSlice := result.Shape().ToSlice()
				dstStrides := dst.Strides(nil)
				resultStrides := result.Strides(nil)
				types1.CopyStridedShaped[float32](dstData, resultData, shapeSlice, dstStrides, resultStrides)
				return dst
			}
			return &result
		}
	default:
		panic(fmt.Sprintf("tensor.MatMulTransposed: unsupported data type: %T", t.Data()))
	}

	panic(fmt.Sprintf("tensor.MatMulTransposed: unsupported tensor shapes: %v × %v", tShape, otherShape))
}

// matMulDims returns M, N and K of C (M x N) = op(A) (M x K) @ op(B) (K x N) from the last two dimensions of
// the stored A and B, where op transposes when asked. It panics when K of A and of B differ.
func matMulDims(aShape, bShape shape.Shape, transposeA, transposeB bool) (M, N, K int) {
	M, K = aShape[len(aShape)-2], aShape[len(aShape)-1]
	K2, N := bShape[len(bShape)-2], bShape[len(bShape)-1]
	if transposeA {
		M, K = K, M
	}
	if transposeB {
		K2, N = N, K2
	}
	if K != K2 {
		panic(fmt.Sprintf("tensor.MatMulTransposed: dimension mismatch: K=%d vs K2=%d", K, K2))
	}
	return M, N, K
}

// matMulResultShape is A's shape (its batch dimensions) with the last two dimensions replaced by M and N.
func matMulResultShape(aShape shape.Shape, M, N int) []int {
	resultShape := make([]int, len(aShape))
	copy(resultShape, aShape)
	resultShape[len(resultShape)-2] = M
	resultShape[len(resultShape)-1] = N
	return resultShape
}

// AddScaled adds a scaled tensor to this tensor in-place: t = t + alpha * other
// Uses fp32 primitive.Axpy internally.
// Returns the tensor itself for method chaining.
// Converts float64 alpha to float32 for internal computation.
// AddScaled computes dst = t + alpha * other (scaled addition).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) AddScaled(dst types.Tensor, other types.Tensor, alpha float64) types.Tensor {
	if t.shape == nil {
		return t
	}
	if IsNil(other) {
		return t
	}
	if !t.Shape().Equal(other.Shape()) {
		panic(fmt.Sprintf("tensor.AddScaled: shape mismatch: %v vs %v", t.Shape(), other.Shape()))
	}

	switch t.Data().(type) {
	case []float32:
		alpha32 := float32(alpha)

		// In-place operation (dst is nil)
		if IsNil(dst) {
			tData := types.GetTensorData[[]float32](t)
			otherData := types.GetTensorData[[]float32](other)

			if t.IsContiguous() && other.IsContiguous() {
				// Use primitive.Axpy for contiguous case
				size := t.Size()
				fp32.Axpy(tData, otherData, 1, 1, size, alpha32)
				return &t
			}

			// Handle strided case manually
			size := t.Size()
			for i := 0; i < size; i++ {
				tData[i] += alpha32 * otherData[i]
			}
			return &t
		}

		// Destination-based operation
		if !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.AddScaled: destination shape mismatch: %v vs %v", dst.Shape(), t.shape))
		}

		// Copy t to dst, then add scaled other
		tData := types.GetTensorData[[]float32](t)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := t.Shape().ToSlice()
		dstStrides := dst.Strides(nil)
		tStrides := t.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
		otherData := types.GetTensorData[[]float32](other)
		otherStrides := other.Strides(nil)

		if shape.IsContiguous(dstStrides, shapeSlice) && shape.IsContiguous(otherStrides, shapeSlice) {
			size := t.Size()
			fp32.Axpy(dstData, otherData, 1, 1, size, alpha32)
			return dst
		}

		// Handle strided case
		size := t.Size()
		for i := 0; i < size; i++ {
			dstData[i] += alpha32 * otherData[i]
		}
		return dst
	default:
		panic(fmt.Sprintf("tensor.AddScaled: unsupported data type: %T", t.Data()))
	}
}
