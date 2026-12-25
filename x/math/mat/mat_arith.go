// Transpose, element-wise arithmetic and the matrix, diagonal and vector products.

package mat

import (
	"unsafe"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Transpose writes the transpose of m1 into the receiver and returns it. The receiver must have at least m1.Cols() rows and m1.Rows() columns, else it panics; it must not alias m1.
func (m Matrix) Transpose(m1 matTypes.Matrix) matTypes.Matrix {
	src := m1.View().(Matrix)
	rows := len(src)
	cols := len(src[0])
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			m[j][i] = src[i][j]
		}
	}
	return m
}

// Add adds m1 element-wise into the receiver and returns it. m1 must have at least as many elements as the receiver in flat order, else it panics; an empty receiver is returned unchanged.
func (m Matrix) Add(m1 matTypes.Matrix) matTypes.Matrix {
	rows := len(m)
	if rows == 0 {
		return m
	}
	cols := len(m[0])
	total := rows * cols
	mFlat := m.Flat()
	m1Flat := m1.Flat()
	fp32.ElemAdd(mFlat, mFlat, m1Flat, []int{total}, []int{1}, []int{1}, []int{1})
	return m
}

// Sub subtracts m1 element-wise from the receiver and returns it. m1 must have at least as many elements as the receiver in flat order, else it panics; an empty receiver is returned unchanged.
func (m Matrix) Sub(m1 matTypes.Matrix) matTypes.Matrix {
	rows := len(m)
	if rows == 0 {
		return m
	}
	cols := len(m[0])
	total := rows * cols
	mFlat := m.Flat()
	m1Flat := m1.Flat()
	fp32.ElemSub(mFlat, mFlat, m1Flat, []int{total}, []int{1}, []int{1}, []int{1})
	return m
}

// MulC multiplies every element by c in place and returns the receiver.
func (m Matrix) MulC(c float32) matTypes.Matrix {
	rows := len(m)
	if rows == 0 {
		return m
	}
	cols := len(m[0])
	total := rows * cols
	mFlat := m.Flat()
	fp32.Scal(mFlat, 1, total, c)
	return m
}

// DivC multiplies every element by 1/c in place and returns the receiver. c == 0 is not checked, so elements become Inf or NaN.
func (m Matrix) DivC(c float32) matTypes.Matrix {
	rows := len(m)
	if rows == 0 {
		return m
	}
	cols := len(m[0])
	total := rows * cols
	mFlat := m.Flat()
	fp32.Scal(mFlat, 1, total, 1.0/c)
	return m
}

// Mul puts the product a*b in the receiver and returns it. The receiver needs at least as many rows and columns as the
// product; a larger one takes the product in its top-left block and keeps the rest. The receiver's rows need not follow
// each other in memory, and the receiver may be a or b.
func (m Matrix) Mul(a matTypes.Matrix, b matTypes.Matrix) matTypes.Matrix {
	aMat := a.View().(Matrix)
	bMat := b.View().(Matrix)
	M := len(aMat)
	if M == 0 {
		return m
	}
	N := len(bMat[0])
	K := len(bMat)
	if len(m) < M || len(m[0]) < N {
		panic("mat.Matrix.Mul: destination too small")
	}
	aFlat := aMat.Flat()
	bFlat := bMat.Flat()
	ldC := N
	ldA := K
	ldB := N
	if mFlat, ok := m.flatOfShape(M, N); ok && !sameMemory(mFlat, aFlat) && !sameMemory(mFlat, bFlat) {
		fp32.Gemm_NN(mFlat, aFlat, bFlat, ldC, ldA, ldB, M, N, K, 1.0, 0.0)
		return m
	}
	// The receiver is not an M x N block in one piece, or it shares memory with an operand that Gemm would overwrite
	// before it has read it: make the product apart and copy it in.
	prod := make([]float32, M*N)
	fp32.Gemm_NN(prod, aFlat, bFlat, ldC, ldA, ldB, M, N, K, 1.0, 0.0)
	for i := 0; i < M; i++ {
		copy(m[i][:N], prod[i*N:(i+1)*N])
	}
	return m
}

// flatOfShape is the receiver's own storage as one slice, when the receiver is exactly rows x cols and its rows follow
// each other in memory.
func (m Matrix) flatOfShape(rows, cols int) ([]float32, bool) {
	if len(m) != rows || len(m[0]) != cols || !m.IsContiguous() {
		return nil, false
	}
	return unsafe.Slice(&m[0][0], rows*cols), true
}

// sameMemory reports whether x and y share any element.
func sameMemory(x, y []float32) bool {
	if len(x) == 0 || len(y) == 0 {
		return false
	}
	xs, xe := uintptr(unsafe.Pointer(&x[0])), uintptr(unsafe.Pointer(&x[len(x)-1]))
	ys, ye := uintptr(unsafe.Pointer(&y[0])), uintptr(unsafe.Pointer(&y[len(y)-1]))
	return xs <= ye && ys <= xe
}

// MulDiag writes a*diag(b) into the receiver, scaling column j of a by b[j], and returns the receiver. b must be a vec.Vector with at least a.Cols() elements and the receiver at least a's size, else it panics.
func (m Matrix) MulDiag(a matTypes.Matrix, b vecTypes.Vector) matTypes.Matrix {
	aMat := a.View().(Matrix)
	vecB := b.View().(vec.Vector)
	rows := len(aMat)
	cols := len(aMat[0])
	for i := 0; i < rows; i++ {
		fp32.ElemMul(m[i], aMat[i], vecB, []int{cols}, []int{1}, []int{1}, []int{1})
	}
	return m
}

// MulVec writes m*v into dst and returns dst's view. v and dst must be vec.Vectors, v of length Cols() and dst of length Rows(); dst is overwritten and must not alias v. For an empty receiver it returns dst untouched.
func (m Matrix) MulVec(v vecTypes.Vector, dst vecTypes.Vector) vecTypes.Vector {
	rows := len(m)
	if rows == 0 {
		return dst
	}
	cols := len(m[0])
	matFlat := m.Flat()
	srcVec := v.View().(vec.Vector)
	dstVec := dst.View().(vec.Vector)
	fp32.Gemv_N(dstVec, matFlat, srcVec, cols, rows, cols, 1.0, 0.0)
	return dstVec
}

// MulVecT writes the transpose of m times v into dst and returns dst's view. v must have Rows() elements and dst Cols(); dst is overwritten and must not alias v. For an empty receiver it returns dst untouched.
func (m Matrix) MulVecT(v vecTypes.Vector, dst vecTypes.Vector) vecTypes.Vector {
	rows := len(m)
	if rows == 0 {
		return dst
	}
	cols := len(m[0])
	matFlat := m.Flat()
	srcVec := v.View().(vec.Vector)
	dstVec := dst.View().(vec.Vector)
	fp32.Gemv_T(dstVec, matFlat, srcVec, cols, rows, cols, 1.0, 0.0)
	return dstVec
}
