package mat

import (
	"unsafe"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Matrix layout is row-major.
type Matrix [][]float32

var _ matTypes.Matrix = Matrix(nil)

// New creates a new matrix. Matrix is backed by a flat array. If backing is provided, it must be of length rows*cols, otherwise new backing array is created.
// Matrix layout is row-major.
func New(rows, cols int, backing ...float32) Matrix {
	m := make([][]float32, rows)
	if len(backing) != cols*rows {
		backing = make([]float32, rows*cols)
	}
	s := 0
	for i := range m {
		m[i] = backing[s : s+cols]
		s += cols
	}
	return m
}

// Release implements matTypes.Matrix.Release; it does nothing for this slice-backed type.
func (m Matrix) Release() {
}

// IsContiguous reports whether each row starts in memory right after the previous row ends. It is true for zero or one row, and false if any row in a multi-row matrix is empty.
func (m Matrix) IsContiguous() bool {
	if len(m) <= 1 {
		return true
	}

	// Check if rows are adjacent in memory
	for i := 0; i < len(m)-1; i++ {
		if len(m[i]) == 0 || len(m[i+1]) == 0 {
			return false
		}

		// Check if end of row i is adjacent to start of row i+1
		ptr1 := uintptr(unsafe.Pointer(&m[i][len(m[i])-1]))
		ptr2 := uintptr(unsafe.Pointer(&m[i+1][0]))

		if ptr2-ptr1 != unsafe.Sizeof(float32(0)) {
			return false
		}
	}
	return true
}

// Flat returns flat representation of this matrix
func (m Matrix) Flat() []float32 {
	if len(m) == 0 {
		return nil
	}

	if len(m[0]) == 0 {
		return []float32{}
	}

	rows := len(m)
	cols := len(m[0])

	// Fast path: zero-copy if contiguous
	if m.IsContiguous() {
		return unsafe.Slice((*float32)(unsafe.Pointer(&m[0][0])), rows*cols)
	}

	// Slow path: copy if not contiguous
	result := make([]float32, rows*cols)
	idx := 0
	for i := range m {
		for j := range m[i] {
			result[idx] = m[i][j]
			idx++
		}
	}
	return result
}

// View returns a Matrix view of this matrix.
// The view actually contains slices of original matrix rows.
// This way original matrix can be modified.
func (m Matrix) View() matTypes.Matrix {
	m1 := make(Matrix, len(m))
	for i := range m {
		m1[i] = m[i][:]
	}
	return m1
}

// Rows returns the number of rows.
func (m Matrix) Rows() int {
	return len(m)
}

// Cols returns the length of the first row, or 0 for a matrix with no rows.
func (m Matrix) Cols() int {
	if len(m) == 0 {
		return 0
	}
	return len(m[0])
}

// Rank returns the rank by Gaussian elimination with partial pivoting on a copy; pivots with absolute value <= 1e-6 count as zero. The receiver is not modified, and an empty matrix has rank 0.
func (m Matrix) Rank() int {
	rows := len(m)
	if rows == 0 {
		return 0
	}
	cols := len(m[0])
	if cols == 0 {
		return 0
	}

	if rows <= maxRankSmall && cols <= maxRankSmall {
		return rankSmall(rows, cols, func(i, j int) float32 { return m[i][j] })
	}

	data := make([]float32, rows*cols)
	for i := 0; i < rows; i++ {
		copy(data[i*cols:(i+1)*cols], m[i][:cols])
	}
	return rankFromDense(data, rows, cols)
}

const (
	rankEpsilon  = 1e-6
	maxRankSmall = 4
)

func rankFromDense(data []float32, rows, cols int) int {
	rank := 0
	row := 0
	for col := 0; col < cols && row < rows; col++ {
		pivot := row
		maxVal := float32(0)
		for i := row; i < rows; i++ {
			v := math32.Abs(data[i*cols+col])
			if v > maxVal {
				maxVal = v
				pivot = i
			}
		}

		if maxVal <= rankEpsilon {
			continue
		}

		if pivot != row {
			for j := col; j < cols; j++ {
				pi := pivot*cols + j
				ri := row*cols + j
				data[pi], data[ri] = data[ri], data[pi]
			}
		}

		pivotVal := data[row*cols+col]
		invPivot := 1 / pivotVal
		for j := col; j < cols; j++ {
			idx := row*cols + j
			data[idx] *= invPivot
		}

		for i := 0; i < rows; i++ {
			if i == row {
				continue
			}
			factor := data[i*cols+col]
			if math32.Abs(factor) <= rankEpsilon {
				continue
			}
			for j := col; j < cols; j++ {
				idx := i*cols + j
				data[idx] -= factor * data[row*cols+j]
			}
		}

		rank++
		row++
	}

	return rank
}

func rankSmall(rows, cols int, fetch func(int, int) float32) int {
	var buffer [maxRankSmall * maxRankSmall]float32
	for i := 0; i < rows; i++ {
		for j := 0; j < cols; j++ {
			buffer[i*cols+j] = fetch(i, j)
		}
	}
	return rankFromDense(buffer[:rows*cols], rows, cols)
}

// CopyFrom copies src row by row into the receiver, for as many rows as both have and up to the shorter row length. It does nothing if src is nil or the receiver is empty.
func (m Matrix) CopyFrom(src matTypes.Matrix) {
	if src == nil || len(m) == 0 {
		return
	}

	rows := len(m)
	srcMat := src.View().(Matrix)
	rows = min(rows, len(srcMat))
	for i := 0; i < rows; i++ {
		copy(m[i], srcMat[i])
	}
}

// Rotation2D writes the 2x2 counter-clockwise rotation by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 2x2.
func (m Matrix) Rotation2D(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 2, 2,
		c, -s,
		s, c,
	)
}

// RotationX writes the 3x3 rotation about the X axis by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 3x3.
func (m Matrix) RotationX(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		1, 0, 0,
		0, c, -s,
		0, s, c,
	)
}

// RotationY writes the 3x3 rotation about the Y axis by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 3x3.
func (m Matrix) RotationY(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		c, 0, s,
		0, 1, 0,
		-s, 0, c,
	)
}

// RotationZ writes the 3x3 rotation about the Z axis by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 3x3.
func (m Matrix) RotationZ(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		c, -s, 0,
		s, c, 0,
		0, 0, 1,
	)
}

// Orientation writes a 3x3 rotation into the top-left block and returns the receiver; other elements are left unchanged. q must be a vec.Quaternion (else it panics) read as axis-angle: elements 0-2 are the axis and Theta() (element 3) is the angle in radians; the axis is not normalised here.
func (m Matrix) Orientation(q vecTypes.Quaternion) matTypes.Matrix {
	qVal := q.(vec.Quaternion)
	theta := qVal.Theta() / 2

	qr := math32.Cos(theta)
	s := math32.Sin(theta)
	qi := qVal[0] * s
	qj := qVal[1] * s
	qk := qVal[2] * s

	qjqj := qj * qj
	qiqi := qi * qi
	qkqk := qk * qk
	qiqj := qi * qj
	qjqr := qj * qr
	qiqk := qi * qk
	qiqr := qi * qr
	qkqr := qk * qr
	qjqk := qj * qk
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		1.0-2.0*(qjqj+qkqk),
		2.0*(qiqj+qkqr),
		2.0*(qiqk+qjqr),
		2.0*(qiqj+qkqr),
		1.0-2.0*(qiqi+qkqk),
		2.0*(qjqk+qiqr),
		2.0*(qiqk+qjqr),
		2.0*(qjqk+qiqr),
		1.0-2.0*(qiqi+qjqj),
	)
}

// Eye zeroes every element, then sets m[i][i] to 1 for each row i, and returns the receiver. It panics if a row is shorter than its index.
func (m Matrix) Eye() matTypes.Matrix {
	for i := range m {
		row := m[i][:]
		for j := range row {
			row[j] = 0
		}
	}
	for i := range m {
		m[i][i] = 1
	}
	return m
}

// Row returns row as a vector that shares the matrix's storage, so writes show through. It panics if row is out of range.
func (m Matrix) Row(row int) vecTypes.Vector {
	return vec.Vector(m[row][:])
}

// Col copies column col into v, one element per matrix row, and returns v's view. v must be a vec.Vector with at least Rows() elements, else it panics.
func (m Matrix) Col(col int, v vecTypes.Vector) vecTypes.Vector {
	dst := v.View().(vec.Vector)
	for i, row := range m {
		dst[i] = row[col]
	}
	return dst
}

// SetRow copies v into row, up to the shorter of the two lengths, and returns the receiver. v must be a vec.Vector; it panics if row is out of range.
func (m Matrix) SetRow(row int, v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	copy(m[row][:], src)
	return m
}

// SetCol writes v[i] into m[i][col] for every element of v and returns the receiver. v must be a vec.Vector; it panics if v is longer than Rows() or col is out of range.
func (m Matrix) SetCol(col int, v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	for i, val := range src {
		m[i][col] = val
	}
	return m
}

// SetColFromRow writes v[i] into m[rowStart+i][col], silently dropping elements that fall past the last row, and returns the receiver. v must be a vec.Vector; it panics if col is out of range.
func (m Matrix) SetColFromRow(col int, rowStart int, v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	for i, val := range src {
		if rowStart+i < len(m) {
			m[rowStart+i][col] = val
		}
	}
	return m
}

// GetCol copies column col into dst, stopping at the shorter of Rows() and len(dst), and returns dst's view. dst must be a vec.Vector; it panics if col is out of range.
func (m Matrix) GetCol(col int, dst vecTypes.Vector) vecTypes.Vector {
	out := dst.View().(vec.Vector)
	for i := range m {
		if i < len(out) {
			out[i] = m[i][col]
		}
	}
	return out
}

// Diagonal copies m[i][i] for every row into dst and returns dst's view. dst must be a vec.Vector with at least Rows() elements, else it panics.
func (m Matrix) Diagonal(dst vecTypes.Vector) vecTypes.Vector {
	out := dst.View().(vec.Vector)
	for i, row := range m {
		out[i] = row[i]
	}
	return out
}

// SetDiagonal writes v[i] into m[i][i] for every element of v, leaving other elements unchanged, and returns the receiver. v must be a vec.Vector no longer than the matrix is tall and wide, else it panics.
func (m Matrix) SetDiagonal(v vecTypes.Vector) matTypes.Matrix {
	src := v.View().(vec.Vector)
	for i, val := range src {
		m[i][i] = val
	}
	return m
}

// FromDiagonal creates a square diagonal matrix from diagonal values.
// Size is determined by the number of values provided.
// Returns a matrix with zeros everywhere except the diagonal.
func FromDiagonal(diagonal ...float32) Matrix {
	if len(diagonal) == 0 {
		return nil
	}
	size := len(diagonal)
	m := New(size, size)
	for i := range diagonal {
		m[i][i] = diagonal[i]
	}
	return m
}

// FromVector creates a square diagonal matrix from a vector.
// The vector elements become the diagonal elements of the matrix.
// Returns a matrix with zeros everywhere except the diagonal.
func FromVector(v vecTypes.Vector) Matrix {
	vecSrc := v.View().(vec.Vector)
	if len(vecSrc) == 0 {
		return nil
	}
	size := len(vecSrc)
	m := New(size, size)
	for i := range vecSrc {
		m[i][i] = vecSrc[i]
	}
	return m
}

// Submatrix copies the block of the receiver starting at (row, col) into m1, sized by m1's rows and first-row length, and returns m1's view. It panics if the block exceeds the receiver or m1 has no rows.
func (m Matrix) Submatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	dst := m1.View().(Matrix)
	cols := len(dst[0])
	for i := range dst {
		copy(dst[i], m[row+i][col:cols+col])
	}
	return dst
}

// SetSubmatrix copies m1 into the receiver with m1's top-left at (row, col) and returns the receiver. It panics if m1 does not fit.
func (m Matrix) SetSubmatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	src := m1.View().(Matrix)
	for i := range m[row : row+len(src)] {
		copy(m[row+i][col:col+len(src[i])], src[i])
	}
	return m
}

// SetSubmatrixRaw copies the row-major values m1 as a rows1 x cols1 block with top-left at (row, col) and returns the receiver. It panics if the block does not fit or m1 has fewer than rows1*cols1 values.
func (m Matrix) SetSubmatrixRaw(row, col, rows1, cols1 int, m1 ...float32) matTypes.Matrix {
	for i := 0; i < rows1; i++ {
		copy(m[row+i][col:col+cols1], m1[i*cols1:i*cols1+cols1])
	}
	return m
}

// Clone returns a new contiguous matrix with the same values, using the first row's length for all rows. It returns nil for an empty matrix.
func (m Matrix) Clone() matTypes.Matrix {
	if len(m) == 0 {
		return nil
	}
	m1 := New(len(m), len(m[0]))
	for i, row := range m {
		copy(m1[i], row)
	}
	return m1
}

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

// Det returns the determinant. It is only valid for a square matrix.
// Undefined behavior for non square matrices
func (m Matrix) Det() float32 {
	tmp := m.Clone().(Matrix)

	var ratio float32
	var det float32 = 1
	size := len(tmp)

	for i := 0; i < size; i++ {
		row := tmp[i][:]
		for j := i + 1; j < size; j++ {
			tmpj := tmp[j][:]
			ratio = tmpj[i] / row[i]
			fp32.Axpy(tmpj, row, 1, 1, size, -ratio)
		}
	}

	for i := range tmp {
		det *= tmp[i][i]
	}

	return det
}

// LU decomposition into two triangular matrices
// NOTE: Assume, that l&u matrices are set to zero
// Matrix must be square and M, L and U matrix sizes must be equal
func (m Matrix) LU(L, U matTypes.Matrix) {
	LMat := L.View().(Matrix)
	UMat := U.View().(Matrix)
	size := len(m)

	mFlat := m.Flat()
	LFlat := LMat.Flat()
	UFlat := UMat.Flat()
	ldA := len(m[0])
	ldL := len(LMat[0])
	ldU := len(UMat[0])

	ipiv := make([]int, size)
	if err := fp32.Getrf(mFlat, LFlat, UFlat, ipiv, ldA, ldL, ldU, size, size); err != nil {
		for i := 0; i < size; i++ {
			for k := i; k < size; k++ {
				var sum float32
				for j := 0; j < i; j++ {
					sum += LMat[i][j] * UMat[j][k]
				}
				UMat[i][k] = m[i][k] - sum
			}
			for k := i; k < size; k++ {
				if i == k {
					LMat[i][i] = 1
				} else {
					var sum float32
					for j := 0; j < i; j++ {
						sum += LMat[k][j] * UMat[j][i]
					}
					if UMat[i][i] != 0 {
						LMat[k][i] = (m[k][i] - sum) / UMat[i][i]
					} else {
						LMat[k][i] = 0
					}
				}
			}
		}
	}
}

// Quaternion converts the rotation in the matrix to a quaternion, see
// https://math.stackexchange.com/questions/893984/conversion-of-rotation-matrix-to-quaternion
// The matrix must be at least 3x3.
func (m Matrix) Quaternion() vecTypes.Quaternion {
	var t float32
	var q vec.Quaternion
	if m[2][2] < 0 {
		if m[0][0] > m[1][1] {
			t = 1 + m[0][0] - m[1][1] - m[2][2]
			q = vec.Quaternion{t, m[0][1] + m[1][0], m[2][0] + m[0][2], m[1][2] - m[2][1]}
		} else {
			t = 1 - m[0][0] + m[1][1] - m[2][2]
			q = vec.Quaternion{m[0][1] + m[1][0], t, m[1][2] + m[2][1], m[2][0] - m[0][2]}
		}
	} else {
		if m[0][0] < -m[1][1] {
			t = 1 - m[0][0] - m[1][1] + m[2][2]
			q = vec.Quaternion{m[2][0] + m[0][2], m[1][2] + m[2][1], t, m[0][1] - m[1][0]}
		} else {
			t = 1 + m[0][0] + m[1][1] + m[2][2]
			q = vec.Quaternion{m[1][2] - m[2][1], m[2][0] - m[0][2], m[0][1] - m[1][0], t}
		}
	}
	vec.Vector(q[:]).MulC(0.5 / math32.Sqrt(t))
	return &q
}
