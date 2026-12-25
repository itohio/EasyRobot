package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// MatMul performs matrix multiplication (matches tf.matmul).
// For 2D tensors: [M, K] × [K, N] = [M, N]
// For batched tensors: [B, M, K] × [B, K, N] = [B, M, N] or [M, K] × [B, K, N] = [B, M, N]
// If dst is nil, creates a new tensor.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) MatMul(dst types.Tensor, other types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}
	if IsNil(other) {
		return nil
	}

	tShape := t.Shape()
	otherShape := other.Shape()

	switch t.Data().(type) {
	case []float32:
		// Handle 2D case: [M, K] × [K, N]
		if len(tShape) == 2 && len(otherShape) == 2 {
			return t.matMul2D(other, dst)
		} else if len(tShape) >= 2 && len(otherShape) >= 2 {
			// Handle batched case: [B, M, K] × [B, K, N] or [M, K] × [B, K, N]
			return t.matMulBatched(other, dst)
		}
		panic(fmt.Sprintf("tensor.MatMul: unsupported tensor shapes: %v × %v", tShape, otherShape))
	default:
		panic(fmt.Sprintf("tensor.MatMul: unsupported data type: %T", t.Data()))
	}
}

// gemmOperand returns the data and the leading dimension (the step between rows) of a matrix, or a batch of matrices, for
// the GEMM kernels, which take a leading dimension but assume a unit step inside a row. A contiguous tensor, or a rank 2
// view of rows or of a range of columns of a larger matrix (a Slice), is used in place; any other layout (a transposed
// view, a strided batch) is copied into a contiguous scratch tensor first, only then.
func gemmOperand(m types.Tensor) ([]float32, int) {
	sh := m.Shape()
	cols := sh[len(sh)-1]
	if m.IsContiguous() {
		return types.GetTensorData[[]float32](m), cols
	}
	if len(sh) == 2 {
		var strides [shape.MAX_DIMS]int
		st := m.Strides(strides[:2])
		if st[1] == 1 && st[0] >= cols {
			return types.GetTensorData[[]float32](m), st[0]
		}
	}
	scratch := New(m.DataType(), sh)
	scratch.Copy(m)
	return types.GetTensorData[[]float32](scratch), cols
}

// gemmOperand is gemmOperand(t) for a Tensor receiver: when t is contiguous its data is taken directly, because converting a
// Tensor to a types.Tensor (the argument of the function) copies it to the heap.
func (t Tensor) gemmOperand() ([]float32, int) {
	if t.IsContiguous() {
		return t.float32Data(), t.shape[len(t.shape)-1]
	}
	return gemmOperand(t)
}

// matMul2D performs matrix multiplication for 2D tensors: [M, K] × [K, N] = [M, N]
func (t Tensor) matMul2D(other types.Tensor, dst types.Tensor) types.Tensor {
	tShape := t.Shape()
	otherShape := other.Shape()
	M := tShape[0]
	K := tShape[1]
	K2 := otherShape[0]
	N := otherShape[1]

	if K != K2 {
		panic(fmt.Sprintf("tensor.MatMul: dimension mismatch: %v × %v", tShape, otherShape))
	}

	ldC := N

	// The result's dimensions stay on the stack: a tensor of them is made only when there is no dst.
	resultBuf := [2]int{M, N}
	resultShape := resultBuf[:]
	target, resultData, copyBack := prepareMatMulTarget(t.DataType(), resultShape, dst)

	tData, ldA := t.gemmOperand()
	otherData, ldB := gemmOperand(other)

	fp32.Gemm_NN(
		resultData,
		tData,
		otherData,
		ldC, ldA, ldB,
		M, N, K,
		1.0, 0.0,
	)

	return finalizeMatMulTarget(target, dst, copyBack, resultShape)
}

// matMulBatched handles batched matrix multiplication
func (t Tensor) matMulBatched(other types.Tensor, dst types.Tensor) types.Tensor {
	tShape := t.Shape()
	otherShape := other.Shape()

	// Extract matrix dimensions (last two dimensions)
	if len(tShape) < 2 || len(otherShape) < 2 {
		panic(fmt.Sprintf("tensor.MatMul: need at least 2D tensors, got %v × %v", tShape, otherShape))
	}

	// The batched kernels step through the buffers by whole matrices: strided operands are copied first
	if !t.IsContiguous() {
		contiguous := New(t.DataType(), tShape)
		contiguous.Copy(t)
		t = contiguous
	}
	if !other.IsContiguous() {
		contiguous := New(other.DataType(), otherShape)
		contiguous.Copy(other)
		other = contiguous
	}

	M, K := tShape[len(tShape)-2], tShape[len(tShape)-1]
	K2, N := otherShape[len(otherShape)-2], otherShape[len(otherShape)-1]

	if K != K2 {
		panic(fmt.Sprintf("tensor.MatMul: dimension mismatch: K=%d vs K2=%d", K, K2))
	}

	// Check if we can use batched operations
	tBatchSize := 1
	otherBatchSize := 1
	for i := 0; i < len(tShape)-2; i++ {
		tBatchSize *= tShape[i]
	}
	for i := 0; i < len(otherShape)-2; i++ {
		otherBatchSize *= otherShape[i]
	}

	// For now, handle simple cases:
	// 1. [B, M, K] × [B, K, N] - both batched with same batch size
	// 2. [M, K] × [B, K, N] - broadcast first tensor
	// 3. [B, M, K] × [K, N] - broadcast second tensor

	if tBatchSize == otherBatchSize {
		// Both have same batch size
		return t.matMulSameBatch(other, dst, tBatchSize, M, N, K)
	} else if tBatchSize == 1 && otherBatchSize > 1 {
		// Broadcast first tensor
		return t.matMulBroadcastFirst(other, dst, otherBatchSize, M, N, K)
	} else if tBatchSize > 1 && otherBatchSize == 1 {
		// Broadcast second tensor
		return t.matMulBroadcastSecond(other, dst, tBatchSize, M, N, K)
	}

	panic(fmt.Sprintf("tensor.MatMul: unsupported batch configuration: %v × %v", tShape, otherShape))
}

// matMulSameBatch handles [B, M, K] × [B, K, N]
func (t Tensor) matMulSameBatch(other types.Tensor, dst types.Tensor, batchSize, M, N, K int) types.Tensor {
	ldA := K
	ldB := N
	ldC := N

	tStride := M * K
	otherStride := K * N
	resultStride := M * N

	var resultBuf [shape.MAX_DIMS]int
	resultShape := append(resultBuf[:0], t.shape...)
	resultShape[len(resultShape)-2] = M
	resultShape[len(resultShape)-1] = N
	target, resultData, copyBack := prepareMatMulTarget(t.DataType(), resultShape, dst)

	tData := t.float32Data()
	otherData := types.GetTensorData[[]float32](other)

	if t.IsContiguous() && other.IsContiguous() {
		fp32.GemmStrided(
			resultData,
			tData,
			otherData,
			ldC, ldA, ldB,
			M, N, K,
			1.0, 0.0,
			batchSize,
			tStride,
			otherStride,
			resultStride,
		)
	} else {
		fp32.GemmBatched(
			resultData,
			tData,
			otherData,
			ldC, ldA, ldB,
			M, N, K,
			1.0, 0.0,
			batchSize,
			tStride,
			otherStride,
			resultStride,
		)
	}

	return finalizeMatMulTarget(target, dst, copyBack, resultShape)
}

// matMulBroadcastFirst handles [M, K] × [B, K, N] (broadcast first tensor)
func (t Tensor) matMulBroadcastFirst(other types.Tensor, dst types.Tensor, batchSize, M, N, K int) types.Tensor {
	resultBuf := [3]int{batchSize, M, N}
	resultShape := resultBuf[:]
	target, resultData, copyBack := prepareMatMulTarget(t.DataType(), resultShape, dst)

	sliceSize := K * N
	dstSize := M * N

	tData := t.float32Data()
	otherData := types.GetTensorData[[]float32](other)

	for b := 0; b < batchSize; b++ {
		sliceOffset := b * sliceSize
		dstOffset := b * dstSize
		fp32.Gemm_NN(
			resultData[dstOffset:dstOffset+dstSize],
			tData,
			otherData[sliceOffset:],
			N, K, N,
			M, N, K,
			1.0, 0.0,
		)
	}

	return finalizeMatMulTarget(target, dst, copyBack, resultShape)
}

// matMulBroadcastSecond handles [B, M, K] × [K, N] (broadcast second tensor)
func (t Tensor) matMulBroadcastSecond(other types.Tensor, dst types.Tensor, batchSize, M, N, K int) types.Tensor {
	var resultBuf [shape.MAX_DIMS]int
	resultShape := append(resultBuf[:0], t.shape...)
	resultShape[len(resultShape)-1] = N
	target, resultData, copyBack := prepareMatMulTarget(t.DataType(), resultShape, dst)

	ldA := K
	ldB := N
	ldC := N
	tStride := M * K
	resultStride := M * N

	tData := t.float32Data()
	otherData := types.GetTensorData[[]float32](other)

	for b := 0; b < batchSize; b++ {
		tOffset := b * tStride
		resultOffset := b * resultStride

		fp32.Gemm_NN(
			resultData[resultOffset:resultOffset+resultStride],
			tData[tOffset:],
			otherData,
			ldC, ldA, ldB,
			M, N, K,
			1.0, 0.0,
		)
	}

	return finalizeMatMulTarget(target, dst, copyBack, resultShape)
}

// prepareMatMulTarget returns the tensor the product of dimensions dims is written to, that tensor's data, and whether the
// product must be copied back into dst afterwards: dst itself when it is contiguous, else (and for no dst) a new tensor.
// dims is read and copied, never kept, so the caller can pass a slice of an array on its stack.
func prepareMatMulTarget(dtype types.DataType, dims []int, dst types.Tensor) (types.Tensor, []float32, bool) {
	if IsNil(dst) {
		tmp := New(dtype, shape.Shape(dims).Clone())
		tmpPtr := &tmp
		return tmpPtr, types.GetTensorData[[]float32](tmpPtr), false
	}

	if dst.DataType() != dtype {
		panic(fmt.Sprintf("tensor.MatMul: destination dtype mismatch: expected %v, got %v", dtype, dst.DataType()))
	}
	if !shape.Shape(dims).Equal(dst.Shape()) {
		panic(fmt.Sprintf("tensor.MatMul: destination shape mismatch: expected %v, got %v", shape.Shape(dims).Clone(), dst.Shape()))
	}

	if dst.IsContiguous() && dst.Offset() == 0 {
		return dst, types.GetTensorData[[]float32](dst), false
	}

	tmp := New(dtype, shape.Shape(dims).Clone())
	tmpPtr := &tmp
	return tmpPtr, types.GetTensorData[[]float32](tmpPtr), true
}

func finalizeMatMulTarget(target types.Tensor, dst types.Tensor, copyBack bool, dims []int) types.Tensor {
	if IsNil(dst) {
		return target
	}
	if copyBack {
		dstData := types.GetTensorData[[]float32](dst)
		srcData := types.GetTensorData[[]float32](target)
		dstStrides := dst.Strides(nil)
		srcStrides := target.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, srcData, dims, dstStrides, srcStrides)
		target.Release()
	}
	return dst
}
