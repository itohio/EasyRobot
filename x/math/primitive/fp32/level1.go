package fp32

import (
	"github.com/chewxy/math32"
)

// Axpy computes: y = alpha*x + y
// This is BLAS AXPY operation
func Axpy(y, x []float32, strideY, strideX, n int, alpha float32) {
	if n == 0 {
		return
	}

	py := 0
	px := 0

	for i := 0; i < n; i++ {
		y[py] = alpha*x[px] + y[py]
		py += strideY
		px += strideX
	}
}

// Dot computes: dot = x^T * y
// This is BLAS DOT operation
func Dot(x, y []float32, strideX, strideY, n int) float32 {
	if n == 0 {
		return 0
	}

	acc := float32(0.0)
	px := 0
	py := 0

	for i := 0; i < n; i++ {
		acc += x[px] * y[py]
		px += strideX
		py += strideY
	}

	return acc
}

// Nrm2 computes: norm = ||x||_2 (Euclidean norm)
// This is BLAS NRM2 operation. The sum of squares is taken as it is while it stays in the normal float32 range; when it overflows
// or falls to 0 or into the subnormals, the norm is computed again scaled by the largest element, so a representable norm
// (1.4e20 from elements of 1e20, 1.4e-25 from elements of 1e-25) is not lost to +Inf or 0.
func Nrm2(x []float32, stride, n int) float32 {
	if n == 0 {
		return 0
	}

	acc := float32(0.0)
	px := 0

	for i := 0; i < n; i++ {
		val := x[px]
		acc += val * val
		px += stride
	}

	if acc >= 1.1754944e-38 && acc <= math32.MaxFloat32 { // normal range: the plain result, bit for bit
		return math32.Sqrt(acc)
	}
	return nrm2Scaled(x, stride, n)
}

// nrm2Scaled is Nrm2 for sums of squares that left the normal range: the elements are divided by the largest magnitude, so the
// squares sit between 0 and 1, and the root is multiplied back. A NaN or an infinity in x comes out as NaN or +Inf.
func nrm2Scaled(x []float32, stride, n int) float32 {
	var maxAbs float32
	px := 0
	for i := 0; i < n; i++ {
		v := x[px]
		if v < 0 {
			v = -v
		}
		if v != v {
			return v
		}
		if v > maxAbs {
			maxAbs = v
		}
		px += stride
	}
	if maxAbs == 0 {
		return 0
	}
	if math32.IsInf(maxAbs, 1) {
		return maxAbs
	}
	acc := float32(0.0)
	px = 0
	for i := 0; i < n; i++ {
		v := x[px] / maxAbs
		acc += v * v
		px += stride
	}
	return maxAbs * math32.Sqrt(acc)
}

// Asum computes: sum = ||x||_1 (L1 norm)
// This is BLAS ASUM operation
func Asum(x []float32, stride, n int) float32 {
	if n == 0 {
		return 0
	}

	acc := float32(0.0)
	px := 0

	for i := 0; i < n; i++ {
		val := x[px]
		if val < 0 {
			acc -= val
		} else {
			acc += val
		}
		px += stride
	}

	return acc
}

// Scal computes: x = alpha*x
// This is BLAS SCAL operation
func Scal(x []float32, stride, n int, alpha float32) {
	if n == 0 || alpha == 1.0 {
		return
	}

	px := 0

	for i := 0; i < n; i++ {
		x[px] *= alpha
		px += stride
	}
}

// Copy computes: y = x
// This is BLAS COPY operation
func Copy(y, x []float32, strideY, strideX, n int) {
	if n == 0 {
		return
	}

	py := 0
	px := 0

	for i := 0; i < n; i++ {
		y[py] = x[px]
		py += strideY
		px += strideX
	}
}

// Swap swaps x and y: x ↔ y
// This is BLAS SWAP operation
func Swap(x, y []float32, strideX, strideY, n int) {
	if n == 0 {
		return
	}

	px := 0
	py := 0

	for i := 0; i < n; i++ {
		x[px], y[py] = y[py], x[px]
		px += strideX
		py += strideY
	}
}

// Iamax returns the index of element with maximum absolute value
// This is BLAS IAMAX operation
func Iamax(x []float32, stride, n int) int {
	if n == 0 {
		return -1
	}

	maxVal := float32(0)
	maxIdx := 0
	px := 0

	for i := 0; i < n; i++ {
		val := x[px]
		if val < 0 {
			val = -val
		}
		if val > maxVal {
			maxVal = val
			maxIdx = i
		}
		px += stride
	}

	return maxIdx
}
