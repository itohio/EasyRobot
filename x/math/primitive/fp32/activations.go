package fp32

import (
	"math"

	"github.com/itohio/EasyRobot/x/types/shape"
)

const float32ExpMax = 88.0 // max value for exp to avoid overflow

// ReLU applies the Rectified Linear Unit activation function: dst[i] = max(0, src[i])
// dst and src can be the same slice for in-place operation.
func ReLU(dst, src []float32, size int) {
	if size <= 0 {
		return
	}

	for i := 0; i < size; i++ {
		if src[i] > 0 {
			dst[i] = src[i]
		} else {
			dst[i] = 0
		}
	}
}

// ReLUGrad computes the ReLU gradient: dst[i] = gradOutput[i] * (input[i] > 0 ? 1 : 0)
// dst, gradOutput, and input can be the same slice for in-place operation.
func ReLUGrad(dst, gradOutput, input []float32, size int) {
	if size <= 0 {
		return
	}

	for i := 0; i < size; i++ {
		if input[i] > 0 {
			dst[i] = gradOutput[i]
		} else {
			dst[i] = 0
		}
	}
}

// Sigmoid applies the sigmoid activation function: dst[i] = 1 / (1 + exp(-src[i]))
// dst and src can be the same slice for in-place operation.
func Sigmoid(dst, src []float32, size int) {
	if size <= 0 {
		return
	}

	for i := 0; i < size; i++ {
		x := -src[i]
		if x > float32ExpMax {
			dst[i] = 0.0
		} else if x < -float32ExpMax {
			dst[i] = 1.0
		} else {
			dst[i] = 1.0 / (1.0 + float32(math.Exp(float64(x))))
		}
	}
}

// SigmoidGrad computes the sigmoid gradient: dst[i] = gradOutput[i] * output[i] * (1 - output[i])
// dst, gradOutput, and output can be the same slice for in-place operation.
func SigmoidGrad(dst, gradOutput, output []float32, size int) {
	if size <= 0 {
		return
	}

	for i := 0; i < size; i++ {
		dst[i] = gradOutput[i] * output[i] * (1 - output[i])
	}
}

// Tanh applies the hyperbolic tangent activation function: dst[i] = tanh(src[i])
// dst and src can be the same slice for in-place operation.
func Tanh(dst, src []float32, size int) {
	if size <= 0 {
		return
	}

	for i := 0; i < size; i++ {
		x := float64(src[i])
		dst[i] = float32(math.Tanh(x))
	}
}

// TanhGrad computes the tanh gradient: dst[i] = gradOutput[i] * (1 - output[i]^2)
// dst, gradOutput, and output can be the same slice for in-place operation.
func TanhGrad(dst, gradOutput, output []float32, size int) {
	if size <= 0 {
		return
	}

	for i := 0; i < size; i++ {
		dst[i] = gradOutput[i] * (1 - output[i]*output[i])
	}
}

// Softmax1D applies softmax to a 1D array in-place: dst[i] = exp(dst[i] - max) / sum(exp(dst[j] - max))
func Softmax1D(src, dst []float32, size int) {
	if size <= 0 {
		return
	}

	// Avoid bounds checks by explicitly slicing once
	src = src[:size]
	dst = dst[:size]

	// Find max value for numerical stability
	maxVal := src[0]
	for i := 1; i < size; i++ {
		v := src[i]
		if v > maxVal {
			maxVal = v
		}
	}

	// Compute exp(x - max) and sum
	var sum float32
	for i := 0; i < size; i++ {
		val := float32(math.Exp(float64(src[i] - maxVal)))
		dst[i] = val
		sum += val
	}

	// Normalize
	if sum > 0 {
		invSum := 1.0 / sum
		for i := 0; i < size; i++ {
			dst[i] *= invSum
		}
	}
}

// Softmax2DRows applies softmax along rows (dim=0) of a 2D array.
// For each column j: dst[i][j] = exp(dst[i][j] - max) / sum(exp(dst[k][j] - max))
func Softmax2DRows(dst []float32, rows, cols int) {
	if rows <= 0 || cols <= 0 {
		return
	}

	for j := 0; j < cols; j++ {
		// Find max value in this column
		maxVal := dst[j]
		for i := 1; i < rows; i++ {
			val := dst[i*cols+j]
			if val > maxVal {
				maxVal = val
			}
		}

		// Compute exp(x - max) and sum for this column
		var sum float32
		for i := 0; i < rows; i++ {
			idx := i*cols + j
			val := dst[idx] - maxVal
			dst[idx] = float32(math.Exp(float64(val)))
			sum += dst[idx]
		}

		// Normalize this column
		if sum > 0 {
			invSum := 1.0 / sum
			for i := 0; i < rows; i++ {
				idx := i*cols + j
				dst[idx] *= invSum
			}
		}
	}
}

// Softmax2DCols applies softmax along columns (dim=1) of a 2D array.
// For each row i: dst[i][j] = exp(dst[i][j] - max) / sum(exp(dst[i][k] - max))
func Softmax2DCols(dst []float32, rows, cols int) {
	if rows <= 0 || cols <= 0 {
		return
	}

	for i := 0; i < rows; i++ {
		rowStart := i * cols

		// Find max value in this row
		maxVal := dst[rowStart]
		for j := 1; j < cols; j++ {
			val := dst[rowStart+j]
			if val > maxVal {
				maxVal = val
			}
		}

		// Compute exp(x - max) and sum for this row
		var sum float32
		for j := 0; j < cols; j++ {
			idx := rowStart + j
			val := dst[idx] - maxVal
			dst[idx] = float32(math.Exp(float64(val)))
			sum += dst[idx]
		}

		// Normalize this row
		if sum > 0 {
			invSum := 1.0 / sum
			for j := 0; j < cols; j++ {
				idx := rowStart + j
				dst[idx] *= invSum
			}
		}
	}
}

// Softmax1DGrad computes softmax gradient for 1D case.
// dst[i] = output[i] * (gradOutput[i] - sum(gradOutput[j] * output[j]))
func Softmax1DGrad(dst, gradOutput, output []float32, size int) {
	if size <= 0 {
		return
	}

	// Compute sum(gradOutput[j] * output[j])
	var sum float32
	for i := 0; i < size; i++ {
		sum += gradOutput[i] * output[i]
	}

	// Apply gradient: output[i] * (gradOutput[i] - sum)
	for i := 0; i < size; i++ {
		dst[i] = output[i] * (gradOutput[i] - sum)
	}
}

// Softmax2DRowsGrad computes softmax gradient along rows (dim=0).
// For each column j: dst[i][j] = output[i][j] * (gradOutput[i][j] - sum(gradOutput[k][j] * output[k][j]))
func Softmax2DRowsGrad(dst, gradOutput, output []float32, rows, cols int) {
	if rows <= 0 || cols <= 0 {
		return
	}

	for j := 0; j < cols; j++ {
		// Compute sum for this column
		var sum float32
		for i := 0; i < rows; i++ {
			idx := i*cols + j
			sum += gradOutput[idx] * output[idx]
		}

		// Apply gradient for this column
		for i := 0; i < rows; i++ {
			idx := i*cols + j
			dst[idx] = output[idx] * (gradOutput[idx] - sum)
		}
	}
}

// Softmax2DColsGrad computes softmax gradient along columns (dim=1).
// For each row i: dst[i][j] = output[i][j] * (gradOutput[i][j] - sum(gradOutput[i][k] * output[i][k]))
func Softmax2DColsGrad(dst, gradOutput, output []float32, rows, cols int) {
	if rows <= 0 || cols <= 0 {
		return
	}

	for i := 0; i < rows; i++ {
		rowStart := i * cols

		// Compute sum for this row
		var sum float32
		for j := 0; j < cols; j++ {
			idx := rowStart + j
			sum += gradOutput[idx] * output[idx]
		}

		// Apply gradient for this row
		for j := 0; j < cols; j++ {
			idx := rowStart + j
			dst[idx] = output[idx] * (gradOutput[idx] - sum)
		}
	}
}

// SoftmaxAxis applies softmax along one axis of a contiguous row-major array of any rank, seen as outer x n x inner: for
// each (o, i) the n elements at (o*n+k)*inner+i, k = 0..n-1, become exp(x - max) / sum(exp(x - max)). outer is the product of
// the dimensions before the axis, n the axis length and inner the product of those after it. src and dst may be the same
// slice. It computes in the order of Softmax1D, Softmax2DRows and Softmax2DCols (the axis of a vector, of the rows of a
// matrix, of its columns), whose results it reproduces.
func SoftmaxAxis(dst, src []float32, outer, n, inner int) {
	if outer <= 0 || n <= 0 || inner <= 0 {
		return
	}
	for o := 0; o < outer; o++ {
		for i := 0; i < inner; i++ {
			base := o*n*inner + i

			maxVal := src[base]
			for k := 1; k < n; k++ {
				if v := src[base+k*inner]; v > maxVal {
					maxVal = v
				}
			}

			var sum float32
			for k := 0; k < n; k++ {
				idx := base + k*inner
				dst[idx] = float32(math.Exp(float64(src[idx] - maxVal)))
				sum += dst[idx]
			}

			if sum > 0 {
				invSum := 1.0 / sum
				for k := 0; k < n; k++ {
					dst[base+k*inner] *= invSum
				}
			}
		}
	}
}

// SoftmaxAxisGrad computes the softmax gradient along one axis of a contiguous row-major array of any rank, seen as
// outer x n x inner as in SoftmaxAxis: for each lane dst = output * (gradOutput - sum(gradOutput * output)). dst may be
// gradOutput or output.
func SoftmaxAxisGrad(dst, gradOutput, output []float32, outer, n, inner int) {
	if outer <= 0 || n <= 0 || inner <= 0 {
		return
	}
	for o := 0; o < outer; o++ {
		for i := 0; i < inner; i++ {
			base := o*n*inner + i

			var sum float32
			for k := 0; k < n; k++ {
				idx := base + k*inner
				sum += gradOutput[idx] * output[idx]
			}

			for k := 0; k < n; k++ {
				idx := base + k*inner
				dst[idx] = output[idx] * (gradOutput[idx] - sum)
			}
		}
	}
}

// ReLUGradStride computes ReLU gradient with stride support: dst[i] = gradOutput[i] * (input[i] > 0 ? 1 : 0)
// Supports non-contiguous tensors via stride-based access.
func ReLUGradStride(dst, gradOutput, input []float32, sh []int, stridesDst, stridesGrad, stridesInput []int) {
	size := shape.SizeFromShape(sh)
	if len(sh) == 0 || size == 0 {
		return
	}

	var stridesDstBuf [shape.MAX_DIMS]int
	stridesDst = shape.EnsureStrides(stridesDstBuf[:], stridesDst, sh)
	var stridesGradBuf [shape.MAX_DIMS]int
	stridesGrad = shape.EnsureStrides(stridesGradBuf[:], stridesGrad, sh)
	var stridesInputBuf [shape.MAX_DIMS]int
	stridesInput = shape.EnsureStrides(stridesInputBuf[:], stridesInput, sh)

	if shape.IsContiguous(stridesDst, sh) && shape.IsContiguous(stridesGrad, sh) && shape.IsContiguous(stridesInput, sh) {
		// Fast path for contiguous tensors
		for i := 0; i < size; i++ {
			if input[i] > 0 {
				dst[i] = gradOutput[i]
			} else {
				dst[i] = 0
			}
		}
		return
	}

	// Stride-based path for non-contiguous tensors
	var offsetsArr [3]int
	process := func(indices []int, offsets []int) {
		for {
			dIdx := offsets[0]
			gIdx := offsets[1]
			iIdx := offsets[2]
			if input[iIdx] > 0 {
				dst[dIdx] = gradOutput[gIdx]
			} else {
				dst[dIdx] = 0
			}
			if !shape.AdvanceOffsets3(sh, indices, offsets, stridesDst, stridesGrad, stridesInput) {
				break
			}
		}
	}

	if len(sh) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(sh)], offsetsArr[:3])
		return
	}

	process(make([]int, len(sh)), offsetsArr[:3])
}

// SigmoidGradStride computes sigmoid gradient with stride support: dst[i] = gradOutput[i] * output[i] * (1 - output[i])
// Supports non-contiguous tensors via stride-based access.
func SigmoidGradStride(dst, gradOutput, output []float32, sh []int, stridesDst, stridesGrad, stridesOutput []int) {
	size := shape.SizeFromShape(sh)
	if len(sh) == 0 || size == 0 {
		return
	}

	var stridesDstBuf [shape.MAX_DIMS]int
	stridesDst = shape.EnsureStrides(stridesDstBuf[:], stridesDst, sh)
	var stridesGradBuf [shape.MAX_DIMS]int
	stridesGrad = shape.EnsureStrides(stridesGradBuf[:], stridesGrad, sh)
	var stridesOutputBuf [shape.MAX_DIMS]int
	stridesOutput = shape.EnsureStrides(stridesOutputBuf[:], stridesOutput, sh)

	if shape.IsContiguous(stridesDst, sh) && shape.IsContiguous(stridesGrad, sh) && shape.IsContiguous(stridesOutput, sh) {
		// Fast path for contiguous tensors
		for i := 0; i < size; i++ {
			out := output[i]
			dst[i] = gradOutput[i] * out * (1 - out)
		}
		return
	}

	// Stride-based path for non-contiguous tensors
	var offsetsArr [3]int
	process := func(indices []int, offsets []int) {
		for {
			dIdx := offsets[0]
			gIdx := offsets[1]
			oIdx := offsets[2]
			out := output[oIdx]
			dst[dIdx] = gradOutput[gIdx] * out * (1 - out)
			if !shape.AdvanceOffsets3(sh, indices, offsets, stridesDst, stridesGrad, stridesOutput) {
				break
			}
		}
	}

	if len(sh) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(sh)], offsetsArr[:3])
		return
	}

	process(make([]int, len(sh)), offsetsArr[:3])
}

// TanhGradStride computes tanh gradient with stride support: dst[i] = gradOutput[i] * (1 - output[i]^2)
// Supports non-contiguous tensors via stride-based access.
func TanhGradStride(dst, gradOutput, output []float32, sh []int, stridesDst, stridesGrad, stridesOutput []int) {
	size := shape.SizeFromShape(sh)
	if len(sh) == 0 || size == 0 {
		return
	}

	var stridesDstBuf [shape.MAX_DIMS]int
	stridesDst = shape.EnsureStrides(stridesDstBuf[:], stridesDst, sh)
	var stridesGradBuf [shape.MAX_DIMS]int
	stridesGrad = shape.EnsureStrides(stridesGradBuf[:], stridesGrad, sh)
	var stridesOutputBuf [shape.MAX_DIMS]int
	stridesOutput = shape.EnsureStrides(stridesOutputBuf[:], stridesOutput, sh)

	if shape.IsContiguous(stridesDst, sh) && shape.IsContiguous(stridesGrad, sh) && shape.IsContiguous(stridesOutput, sh) {
		// Fast path for contiguous tensors
		for i := 0; i < size; i++ {
			out := output[i]
			dst[i] = gradOutput[i] * (1 - out*out)
		}
		return
	}

	// Stride-based path for non-contiguous tensors
	var offsetsArr [3]int
	process := func(indices []int, offsets []int) {
		for {
			dIdx := offsets[0]
			gIdx := offsets[1]
			oIdx := offsets[2]
			out := output[oIdx]
			dst[dIdx] = gradOutput[gIdx] * (1 - out*out)
			if !shape.AdvanceOffsets3(sh, indices, offsets, stridesDst, stridesGrad, stridesOutput) {
				break
			}
		}
	}

	if len(sh) <= shape.MAX_DIMS {
		var indicesArr [shape.MAX_DIMS]int
		process(indicesArr[:len(sh)], offsetsArr[:3])
		return
	}

	process(make([]int, len(sh)), offsetsArr[:3])
}
