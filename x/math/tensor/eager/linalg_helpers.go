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
		// The matrix is used in place through its row step (a view of rows or columns) or as a contiguous copy; the vector
		// and the result are contiguous, or copied (the result back) when strided.
		matrixData, ldA := gemmOperand(matrix)
		vectorData := types.GetTensorData[[]float32](contiguousCopy(vector))
		target, strided := scratchFor(result)
		resultData := types.GetTensorData[[]float32](target)

		// Use primitive.Gemv_T
		fp32.Gemv_T(
			resultData, // y (output)
			matrixData, // A (matrix)
			vectorData, // x (vector)
			ldA, M, N,  // leading dimension, rows, cols
			float32(alpha), float32(beta), // scaling factors
		)
		result = finishScratch(result, target, strided)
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

	M, N, K := matMulDims(tShape, otherShape, transposeA, transposeB)
	var resultBuf [shape.MAX_DIMS]int
	resultShape := matMulResultShape(resultBuf[:0], tShape, M, N)
	result, inDst := matMulTarget(dst, t.DataType(), resultShape)

	// The data is taken from t and result directly: GetTensorData takes a types.Tensor, and converting
	// a Tensor to one allocates a copy of it.
	tData, ok := t.Data().([]float32)
	if !ok {
		panic(fmt.Sprintf("tensor.MatMulTransposed: unsupported data type: %T", t.Data()))
	}
	otherData := types.GetTensorData[[]float32](other)
	resultData := result.Data().([]float32)

	batches := matMulBatches(tShape, otherShape)
	gemm := gemmFor(transposeA, transposeB)

	// Leading dimensions are the stored row lengths: A and B as they are, before any transposition. A strided
	// operand is used in place when it is a view of rows or columns (its row step is the leading dimension), else
	// as a contiguous copy.
	ldA := tShape[len(tShape)-1]
	ldB := otherShape[len(otherShape)-1]
	if !t.IsContiguous() {
		tData, ldA = gemmOperand(t)
	}
	if !other.IsContiguous() {
		otherData, ldB = gemmOperand(other)
	}
	ldC := N
	tStep, otherStep, resultStep := M*K, K*N, M*N
	for b := 0; b < batches; b++ {
		gemm(
			resultData[b*resultStep:],
			tData[b*tStep:],
			otherData[b*otherStep:],
			ldC, ldA, ldB,
			M, N, K,
			1.0, 0.0,
		)
	}

	return matMulReturn(dst, result, inDst, len(tShape) > 2)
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

// matMulResultShape is A's shape (its batch dimensions) with the last two dimensions replaced by M and N, appended to buf
// (a slice of an array on the caller's stack, so that nothing is allocated for a shape of up to shape.MAX_DIMS dimensions).
func matMulResultShape(buf []int, aShape shape.Shape, M, N int) []int {
	resultShape := append(buf, aShape...)
	resultShape[len(resultShape)-2] = M
	resultShape[len(resultShape)-1] = N
	return resultShape
}

// matMulBatches returns the number of matrix products: the product of the batch dimensions, which A and B must
// share. It panics when the ranks or a batch dimension differ.
func matMulBatches(aShape, bShape shape.Shape) int {
	if len(aShape) != len(bShape) {
		panic(fmt.Sprintf("tensor.MatMulTransposed: unsupported tensor shapes: %v × %v", aShape, bShape))
	}
	batches := 1
	for i := 0; i < len(aShape)-2; i++ {
		if aShape[i] != bShape[i] {
			panic(fmt.Sprintf("tensor.MatMulTransposed: batch dimension mismatch: %v vs %v", aShape, bShape))
		}
		batches *= aShape[i]
	}
	return batches
}

// matMulTarget returns the tensor the product is written to: dst itself (inDst) when it is a contiguous eager Tensor
// of the result's shape, so nothing is copied; else a new tensor of dtype, which gets a copy of resultShape.
func matMulTarget(dst types.Tensor, dtype types.DataType, resultShape []int) (result Tensor, inDst bool) {
	if dstTensor, ok := dst.(Tensor); ok && dstTensor.IsContiguous() && dstTensor.Shape().Equal(resultShape) {
		return dstTensor, true
	}
	return New(dtype, shape.Shape(resultShape).Clone()), false
}

// gemmKernel is the shape of the fp32 Gemm_NN, Gemm_NT, Gemm_TN and Gemm_TT kernels.
type gemmKernel func(c, a, b []float32, ldC, ldA, ldB, M, N, K int, alpha, beta float32)

// gemmFor returns the kernel that multiplies with A and B transposed as asked, so the operands are
// never copied into transposed form.
func gemmFor(transposeA, transposeB bool) gemmKernel {
	switch {
	case transposeA && transposeB:
		return fp32.Gemm_TT
	case transposeA:
		return fp32.Gemm_TN
	case transposeB:
		return fp32.Gemm_NT
	default:
		return fp32.Gemm_NN
	}
}

// matMulReturn returns what MatMulTransposed returns. With a dst that was not written to directly, the
// product is copied into it first (dst's strides are respected). Without dst, the result is returned: as a
// Tensor for 2D operands, as a *Tensor for batched ones.
func matMulReturn(dst types.Tensor, result Tensor, inDst, batched bool) types.Tensor {
	// Only the batched return below takes the address of a Tensor: it takes the address of a copy, so that result does not
	// move to the heap in every call.
	if dst != nil {
		if !inDst {
			resultData := result.Data().([]float32)
			dstData := types.GetTensorData[[]float32](dst)
			// Strides(nil) returns the stored strides without copying.
			types1.CopyStridedShaped[float32](dstData, resultData, result.Shape().ToSlice(), dst.Strides(nil), result.Strides(nil))
		}
		return dst
	}
	if batched {
		r := result
		return &r
	}
	return result
}

// addScaledStrided does target += alpha * other for operands with any strides: other is copied (strides honoured) into
// a contiguous scratch tensor, scaled, and added with Add, which honours the strides of target.
func addScaledStrided(target, other types.Tensor, alpha float32) {
	scratch := New(types.FP32, other.Shape())
	scratch.Copy(other)
	scratch.ScalarMul(nil, float64(alpha))
	target.Add(target, scratch)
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

			// Strided operand: the kernel above and a linear loop would pair the wrong elements
			addScaledStrided(t, other, alpha32)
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

		// Strided operand or destination
		addScaledStrided(dst, other, alpha32)
		return dst
	default:
		panic(fmt.Sprintf("tensor.AddScaled: unsupported data type: %T", t.Data()))
	}
}
