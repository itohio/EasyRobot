package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// originalMatMulTransposed is Tensor.MatMulTransposed as it was before it was split into steps, kept word for
// word (but for the receiver, now the first argument, and this name) so that the method as it is can be
// compared with it on random inputs: TestMatMulTransposedAgainstTheOriginal.
func originalMatMulTransposed(t Tensor, dst types.Tensor, other types.Tensor, transposeA, transposeB bool) types.Tensor {
	if t.shape == nil || other == nil || other.Shape() == nil {
		return nil
	}

	tShape := t.Shape()
	otherShape := other.Shape()

	if len(tShape) < 2 || len(otherShape) < 2 {
		panic(fmt.Sprintf("tensor.MatMulTransposed: tensors must be at least 2D, got %v × %v", tShape, otherShape))
	}

	// Extract last 2 dimensions for matrix multiplication
	M := tShape[len(tShape)-2]
	K1 := tShape[len(tShape)-1]
	K2 := otherShape[len(otherShape)-2]
	N := otherShape[len(otherShape)-1]

	if transposeA {
		M, K1 = K1, M // Swap when transposing A
	}
	if transposeB {
		K2, N = N, K2 // Swap when transposing B
	}

	if K1 != K2 {
		panic(fmt.Sprintf("tensor.MatMulTransposed: dimension mismatch: K=%d vs K2=%d", K1, K2))
	}

	// Determine output shape (same batch dimensions as t)
	resultShape := make([]int, len(tShape))
	copy(resultShape, tShape)
	resultShape[len(resultShape)-2] = M
	resultShape[len(resultShape)-1] = N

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
			otherStride := K2 * N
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
