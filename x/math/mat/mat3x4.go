package mat

import (
	"fmt"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Matrix3x4 is a 3x4 matrix of float32, held by value.
//
// A method that returns a matTypes.Matrix or a vecTypes.Vector returns the value boxed in the interface: one heap
// allocation when the caller keeps the result as an interface, which the signature forces, and none when the caller
// asserts it back to the concrete type at once: Add, Sub, Transpose, Mul, MulDiag, MulC, DivC, MulVec, MulVecT, Row,
// Col, Diagonal and Clone are inlined (Mul and MulDiag through a kernel that returns the concrete type), so the box
// stays on the caller's stack. None of them keeps its operands, whether a value, a pointer or a Matrix.
type Matrix3x4 [3][4]float32

var _ matTypes.Matrix = Matrix3x4{}

// Release does nothing: a Matrix3x4 holds its elements by value and owns nothing to give back.
func (m Matrix3x4) Release() {
}

// View returns a slice-backed Matrix holding a copy of m's elements (it allocates); writing to the result does not
// change m.
func (m Matrix3x4) View() matTypes.Matrix {
	return Matrix{
		[]float32{m[0][0], m[0][1], m[0][2], m[0][3]},
		[]float32{m[1][0], m[1][1], m[1][2], m[1][3]},
		[]float32{m[2][0], m[2][1], m[2][2], m[2][3]},
	}
}

// Rows returns 3, the fixed number of rows.
func (m Matrix3x4) Rows() int { return 3 }

// Cols returns 4, the fixed number of columns.
func (m Matrix3x4) Cols() int { return 4 }

// Rank returns the rank by Gaussian elimination with partial pivoting on a copy; pivots with absolute value <= 1e-6
// count as zero (as Matrix.Rank).
func (m Matrix3x4) Rank() int {
	return rankSmall(3, 4, func(i, j int) float32 { return m[i][j] })
}

// IsContiguous reports true: the elements form one array.
func (m Matrix3x4) IsContiguous() bool { return true }

// New3x4 returns the Matrix3x4 of the first 12 values of arr in row-major order. With fewer than 12 values the result
// is all zeros, without a panic; extra values are ignored.
func New3x4(arr ...float32) Matrix3x4 {
	var out Matrix3x4
	if len(arr) >= 12 {
		out[0][0], out[0][1], out[0][2], out[0][3] = arr[0], arr[1], arr[2], arr[3]
		out[1][0], out[1][1], out[1][2], out[1][3] = arr[4], arr[5], arr[6], arr[7]
		out[2][0], out[2][1], out[2][2], out[2][3] = arr[8], arr[9], arr[10], arr[11]
	}
	return out
}

// CopyFrom does nothing: m is a value, so a method cannot change the caller's matrix. Use SetSubmatrix(0, 0, src),
// which returns the new value.
func (m Matrix3x4) CopyFrom(src matTypes.Matrix) {
	// noop
}

// Flat returns the 12 elements in row-major order as a new slice; writing to it does not change m.
func (m Matrix3x4) Flat() []float32 {
	return []float32{
		m[0][0], m[0][1], m[0][2], m[0][3],
		m[1][0], m[1][1], m[1][2], m[1][3],
		m[2][0], m[2][1], m[2][2], m[2][3],
	}
}

// RotationX returns a copy of m whose top-left 3x3 block is the rotation about the X axis by a radians, {{1, 0, 0},
// {0, cos a, -sin a}, {0, sin a, cos a}}; the other elements of m are kept.
func (m Matrix3x4) RotationX(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = 1, 0, 0
	res[1][0], res[1][1], res[1][2] = 0, c, -s
	res[2][0], res[2][1], res[2][2] = 0, s, c
	return res
}

// RotationY returns a copy of m whose top-left 3x3 block is the rotation about the Y axis by a radians, {{cos a, 0,
// sin a}, {0, 1, 0}, {-sin a, 0, cos a}}; the other elements of m are kept.
func (m Matrix3x4) RotationY(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = c, 0, s
	res[1][0], res[1][1], res[1][2] = 0, 1, 0
	res[2][0], res[2][1], res[2][2] = -s, 0, c
	return res
}

// RotationZ returns a copy of m whose top-left 3x3 block is the rotation about the Z axis by a radians, {{cos a, -sin
// a, 0}, {sin a, cos a, 0}, {0, 0, 1}}; the other elements of m are kept.
func (m Matrix3x4) RotationZ(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = c, -s, 0
	res[1][0], res[1][1], res[1][2] = s, c, 0
	res[2][0], res[2][1], res[2][2] = 0, 0, 1
	return res
}

// Rotation2D is RotationZ(a).
func (m Matrix3x4) Rotation2D(a float32) matTypes.Matrix {
	return m.RotationZ(a)
}

// Orientation returns a copy of m whose top-left 3x3 block is the rotation matrix of the quaternion q (x, y, z, w);
// the other elements of m are kept. q is read through its XYZW components, so any 4-component quaternion type works; a
// nil q or another length panics. q is not normalised: a quaternion that is not a unit gives a block that is not a
// rotation.
func (m Matrix3x4) Orientation(q vecTypes.Quaternion) matTypes.Matrix {
	rot := rotationFromQuaternion(q, "Matrix3x4.Orientation")
	res := m
	for i := 0; i < 3; i++ {
		res[i][0], res[i][1], res[i][2] = rot[i][0], rot[i][1], rot[i][2]
	}
	return res
}

// asMatrix3x4 is arg as a Matrix3x4: the value or the pointer; op names the method for the panic that refuses another
// type. The hot methods take a value with their own assertion and call this for anything else, so that what they
// do for a value is no more than an assertion; it is not inlined, so as not to weigh on them.
//
//go:noinline
func asMatrix3x4(arg matTypes.Matrix, op string) Matrix3x4 {
	switch v := arg.(type) {
	case Matrix3x4:
		return v
	case *Matrix3x4:
		return *v
	}
	panic(unsupportedMatrix(op, arg))
}

// Eye returns the 3x4 matrix with ones on the main diagonal and zeros elsewhere; the receiver's elements are not used.
func (m Matrix3x4) Eye() matTypes.Matrix {
	return Matrix3x4{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}}
}

// Row returns row i as a vec.Vector4D copy. It panics with an index error if row is outside [0, 3).
func (m Matrix3x4) Row(row int) vecTypes.Vector {
	if row < 0 || row >= 3 {
		panic(indexError{"Matrix3x4.Row", row})
	}
	return vec.Vector4D{m[row][0], m[row][1], m[row][2], m[row][3]}
}

// Col returns column col as a vec.Vector3D copy; the vector argument is ignored. It panics with an index error if col
// is outside [0, 4).
func (m Matrix3x4) Col(col int, _ vecTypes.Vector) vecTypes.Vector {
	if col < 0 || col >= 4 {
		panic(indexError{"Matrix3x4.Col", col})
	}
	return vec.Vector3D{m[0][col], m[1][col], m[2][col]}
}

// SetRow returns a copy of m with row row replaced by v; m is unchanged. v must be a vec.Vector4D value or a
// *vec.Vector4D: any other type panics at the type assertion. It panics if row is outside [0, 3).
func (m Matrix3x4) SetRow(row int, v vecTypes.Vector) matTypes.Matrix {
	if row < 0 || row >= 3 {
		panic(fmt.Sprintf("Matrix3x4.SetRow: index %d out of range", row))
	}
	var vecVal vec.Vector4D
	if p, ok := v.(*vec.Vector4D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector4D)
	}
	res := m
	res[row][0], res[row][1], res[row][2], res[row][3] = vecVal[0], vecVal[1], vecVal[2], vecVal[3]
	return res
}

// SetCol returns a copy of m with column col replaced by v; m is unchanged. v must be a vec.Vector3D value or a
// *vec.Vector3D: any other type panics at the type assertion. It panics if col is outside [0, 4).
func (m Matrix3x4) SetCol(col int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 4 {
		panic(fmt.Sprintf("Matrix3x4.SetCol: index %d out of range", col))
	}
	var vecVal vec.Vector3D
	if p, ok := v.(*vec.Vector3D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector3D)
	}
	res := m
	res[0][col], res[1][col], res[2][col] = vecVal[0], vecVal[1], vecVal[2]
	return res
}

// SetColFromRow returns a copy of m in which v[i] is written to element [rowStart+i][col], for as long as the row
// exists; the rest of m is kept and m is unchanged. v must be a vec.Vector3D value or a *vec.Vector3D (any other type
// panics at the type assertion). It panics if col is outside [0, 4) or rowStart outside [0, 3).
func (m Matrix3x4) SetColFromRow(col int, rowStart int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 4 {
		panic(fmt.Sprintf("Matrix3x4.SetColFromRow: column %d out of range", col))
	}
	if rowStart < 0 || rowStart > 2 {
		panic(fmt.Sprintf("Matrix3x4.SetColFromRow: rowStart %d out of range", rowStart))
	}
	var vecVal vec.Vector3D
	if p, ok := v.(*vec.Vector3D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector3D)
	}
	res := m
	for i := 0; i+rowStart < 3 && i < len(vecVal); i++ {
		res[rowStart+i][col] = vecVal[i]
	}
	return res
}

// Submatrix returns m itself when row and col are both 0 and panics for any other position: a fixed-size matrix has no
// smaller submatrix to give. The destination argument is ignored.
func (m Matrix3x4) Submatrix(row, col int, _ matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return m
	}
	panic("Matrix3x4.Submatrix: unsupported submatrix extraction")
}

// SetSubmatrix returns m1 as a Matrix3x4 when row and col are both 0, that is, it replaces the whole matrix; m1 may be
// a Matrix3x4 or a *Matrix3x4, anything else panics. It panics for any other placement.
func (m Matrix3x4) SetSubmatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return asMatrix3x4(m1, "Matrix3x4.SetSubmatrix")
	}
	panic("Matrix3x4.SetSubmatrix: unsupported placement")
}

// SetSubmatrixRaw returns a copy of m whose top-left 3x3 block is the first 9 values of m1 in row-major order; the 4th
// column of m is kept. It requires row and col 0, rows1 and cols1 3 and at least 9 values, and panics otherwise.
func (m Matrix3x4) SetSubmatrixRaw(row, col, rows1, cols1 int, m1 ...float32) matTypes.Matrix {
	if row == 0 && col == 0 && rows1 == 3 && cols1 == 3 && len(m1) >= 9 {
		res := m
		for i := 0; i < 3; i++ {
			res[i][0], res[i][1], res[i][2] = m1[i*3], m1[i*3+1], m1[i*3+2]
		}
		return res
	}
	panic("Matrix3x4.SetSubmatrixRaw: unsupported parameters")
}

// Clone returns m: as a value, it is its own copy.
func (m Matrix3x4) Clone() matTypes.Matrix { return m }

// Transpose returns the Matrix4x3 transpose of m1, a Matrix3x4 or a *Matrix3x4; any other type panics. The receiver's
// elements are not used.
func (m Matrix3x4) Transpose(m1 matTypes.Matrix) matTypes.Matrix {
	var src Matrix3x4
	switch v := m1.(type) {
	case Matrix3x4:
		src = v
	case *Matrix3x4:
		src = *v
	default:
		panic("mat: Matrix3x4.Transpose: operand must be Matrix3x4 or *Matrix3x4")
	}
	var res Matrix4x3
	for j := 0; j < 4; j++ {
		res[j][0] = src[0][j]
		res[j][1] = src[1][j]
		res[j][2] = src[2][j]
	}
	return res
}

// Add returns the element-wise sum m + m1 as a new value; m1 must be a Matrix3x4 or a *Matrix3x4, anything else
// panics. Neither operand is changed.
func (m Matrix3x4) Add(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix3x4
	switch v := m1.(type) {
	case Matrix3x4:
		other = v
	case *Matrix3x4:
		other = *v
	default:
		panic("mat: Matrix3x4.Add: operand must be Matrix3x4 or *Matrix3x4")
	}
	res := m
	for j := 0; j < 4; j++ {
		res[0][j] += other[0][j]
		res[1][j] += other[1][j]
		res[2][j] += other[2][j]
	}
	return res
}

// Sub returns the element-wise difference m - m1 as a new value; m1 must be a Matrix3x4 or a *Matrix3x4, anything else
// panics. Neither operand is changed.
func (m Matrix3x4) Sub(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix3x4
	switch v := m1.(type) {
	case Matrix3x4:
		other = v
	case *Matrix3x4:
		other = *v
	default:
		panic("mat: Matrix3x4.Sub: operand must be Matrix3x4 or *Matrix3x4")
	}
	res := m
	for j := 0; j < 4; j++ {
		res[0][j] -= other[0][j]
		res[1][j] -= other[1][j]
		res[2][j] -= other[2][j]
	}
	return res
}

// MulC returns m with every element multiplied by c; m is unchanged.
func (m Matrix3x4) MulC(c float32) matTypes.Matrix {
	res := m
	for i := 0; i < 3; i++ {
		res[i][0] *= c
		res[i][1] *= c
		res[i][2] *= c
		res[i][3] *= c
	}
	return res
}

// DivC returns m with every element multiplied by 1/c, the reciprocal being computed once; m is unchanged. It panics
// if c is 0.
func (m Matrix3x4) DivC(c float32) matTypes.Matrix {
	if c == 0 {
		panic("Matrix3x4.DivC: divide by zero")
	}
	inv := 1 / c
	res := m
	for i := 0; i < 3; i++ {
		res[i][0] *= inv
		res[i][1] *= inv
		res[i][2] *= inv
		res[i][3] *= inv
	}
	return res
}

// Mul returns the Matrix3x4 a*b, for a Matrix3x4 a and a Matrix4x4 b (3x4 times 4x4). The receiver is not used.
func (m Matrix3x4) Mul(a matTypes.Matrix, b matTypes.Matrix) matTypes.Matrix {
	var res Matrix3x4
	mul3x4(&res, a, b)
	return res
}

// mul3x4 writes Matrix3x4.Mul to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mul3x4(dst *Matrix3x4, a, b matTypes.Matrix) {
	left, ok := a.(Matrix3x4)
	if !ok {
		left = asMatrix3x4(a, "Matrix3x4.Mul.left")
	}
	right, ok := b.(Matrix4x4)
	if !ok {
		right = asMatrix4x4(b, "Matrix3x4.Mul.right")
	}
	dst[0][0] = left[0][0]*right[0][0] + left[0][1]*right[1][0] + left[0][2]*right[2][0] + left[0][3]*right[3][0]
	dst[0][1] = left[0][0]*right[0][1] + left[0][1]*right[1][1] + left[0][2]*right[2][1] + left[0][3]*right[3][1]
	dst[0][2] = left[0][0]*right[0][2] + left[0][1]*right[1][2] + left[0][2]*right[2][2] + left[0][3]*right[3][2]
	dst[0][3] = left[0][0]*right[0][3] + left[0][1]*right[1][3] + left[0][2]*right[2][3] + left[0][3]*right[3][3]

	dst[1][0] = left[1][0]*right[0][0] + left[1][1]*right[1][0] + left[1][2]*right[2][0] + left[1][3]*right[3][0]
	dst[1][1] = left[1][0]*right[0][1] + left[1][1]*right[1][1] + left[1][2]*right[2][1] + left[1][3]*right[3][1]
	dst[1][2] = left[1][0]*right[0][2] + left[1][1]*right[1][2] + left[1][2]*right[2][2] + left[1][3]*right[3][2]
	dst[1][3] = left[1][0]*right[0][3] + left[1][1]*right[1][3] + left[1][2]*right[2][3] + left[1][3]*right[3][3]

	dst[2][0] = left[2][0]*right[0][0] + left[2][1]*right[1][0] + left[2][2]*right[2][0] + left[2][3]*right[3][0]
	dst[2][1] = left[2][0]*right[0][1] + left[2][1]*right[1][1] + left[2][2]*right[2][1] + left[2][3]*right[3][1]
	dst[2][2] = left[2][0]*right[0][2] + left[2][1]*right[1][2] + left[2][2]*right[2][2] + left[2][3]*right[3][2]
	dst[2][3] = left[2][0]*right[0][3] + left[2][1]*right[1][3] + left[2][2]*right[2][3] + left[2][3]*right[3][3]
}

// MulDiag returns a with its column j multiplied by b[j], that is a*diag(b); a is a Matrix3x4 (value or pointer) and b
// a vec.Vector4D value or a *vec.Vector4D, anything else panics. The receiver's elements are not used.
func (m Matrix3x4) MulDiag(a matTypes.Matrix, b vecTypes.Vector) matTypes.Matrix {
	var res Matrix3x4
	mulDiag3x4(&res, a, b)
	return res
}

// mulDiag3x4 writes Matrix3x4.MulDiag to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mulDiag3x4(dst *Matrix3x4, a matTypes.Matrix, b vecTypes.Vector) {
	src, ok := a.(Matrix3x4)
	if !ok {
		src = asMatrix3x4(a, "Matrix3x4.MulDiag")
	}
	var diag vec.Vector4D
	if p, ok := b.(*vec.Vector4D); ok {
		diag = *p
	} else {
		diag = b.(vec.Vector4D)
	}
	dst[0][0] = src[0][0] * diag[0]
	dst[0][1] = src[0][1] * diag[1]
	dst[0][2] = src[0][2] * diag[2]
	dst[0][3] = src[0][3] * diag[3]
	dst[1][0] = src[1][0] * diag[0]
	dst[1][1] = src[1][1] * diag[1]
	dst[1][2] = src[1][2] * diag[2]
	dst[1][3] = src[1][3] * diag[3]
	dst[2][0] = src[2][0] * diag[0]
	dst[2][1] = src[2][1] * diag[1]
	dst[2][2] = src[2][2] * diag[2]
	dst[2][3] = src[2][3] * diag[3]
}

// MulVec returns m*v as a vec.Vector3D; v must be a vec.Vector4D value or a *vec.Vector4D, anything else panics. The
// destination argument is ignored.
func (m Matrix3x4) MulVec(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	var vecVal vec.Vector4D
	if p, ok := v.(*vec.Vector4D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector4D)
	}
	var res vec.Vector3D
	for i := range res {
		res[i] = m[i][0]*vecVal[0] + m[i][1]*vecVal[1] + m[i][2]*vecVal[2] + m[i][3]*vecVal[3]
	}
	return res
}

// MulVecT returns the transpose of m times v, mᵀ*v, as a vec.Vector4D; v must be a vec.Vector3D value or a
// *vec.Vector3D, anything else panics. The destination argument is ignored.
func (m Matrix3x4) MulVecT(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	var vecVal vec.Vector3D
	if p, ok := v.(*vec.Vector3D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector3D)
	}
	var res vec.Vector4D
	for j := range res {
		res[j] = m[0][j]*vecVal[0] + m[1][j]*vecVal[1] + m[2][j]*vecVal[2]
	}
	return res
}

// Det always panics: the determinant is undefined for a non-square matrix.
func (m Matrix3x4) Det() float32 {
	panic("Matrix3x4.Det: undefined for non-square matrices")
}

// LU always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) LU(matTypes.Matrix, matTypes.Matrix) {
	panic("Matrix3x4.LU: unsupported for rectangular matrices")
}

// Quaternion returns the quaternion of the upper-left 3x3 rotation block, as Matrix3x3.Quaternion
// does; the rest of the matrix is ignored.
func (m Matrix3x4) Quaternion() vecTypes.Quaternion {
	rot := Matrix3x3{
		{m[0][0], m[0][1], m[0][2]},
		{m[1][0], m[1][1], m[1][2]},
		{m[2][0], m[2][1], m[2][2]},
	}
	return rot.Quaternion()
}

// Cholesky always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) Cholesky(matTypes.Matrix) error {
	panic("Matrix3x4.Cholesky: unsupported for rectangular matrices")
}

// CholeskySolve always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) CholeskySolve(vecTypes.Vector, vecTypes.Vector) error {
	panic("Matrix3x4.CholeskySolve: unsupported for rectangular matrices")
}

// QRDecompose always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) QRDecompose(*matTypes.QRResult) error {
	panic("Matrix3x4.QRDecompose: unsupported for rectangular matrices")
}

// QR always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) QR(*matTypes.QRResult) error {
	panic("Matrix3x4.QR: unsupported for rectangular matrices")
}

// Inverse always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) Inverse(matTypes.Matrix) error {
	panic("Matrix3x4.Inverse: unsupported for rectangular matrices")
}

// PseudoInverse always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) PseudoInverse(matTypes.Matrix) error {
	panic("Matrix3x4.PseudoInverse: unsupported for rectangular matrices")
}

// DampedLeastSquares always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) DampedLeastSquares(float32, matTypes.Matrix) error {
	panic("Matrix3x4.DampedLeastSquares: unsupported for rectangular matrices")
}

// SVD always panics: it is not defined for a rectangular fixed-size matrix.
func (m Matrix3x4) SVD(*matTypes.SVDResult) error {
	panic("Matrix3x4.SVD: unsupported for rectangular matrices")
}

// GetCol returns column col as a vec.Vector3D copy, like Col; the vector argument is ignored. It panics with an index
// error if col is outside [0, 4).
func (m Matrix3x4) GetCol(col int, _ vecTypes.Vector) vecTypes.Vector {
	return m.Col(col, nil)
}

// Diagonal returns the main diagonal as a vec.Vector3D copy; the vector argument is ignored.
func (m Matrix3x4) Diagonal(_ vecTypes.Vector) vecTypes.Vector {
	return vec.Vector3D{m[0][0], m[1][1], m[2][2]}
}

// SetDiagonal returns a copy of m with its main diagonal replaced by v; m is unchanged. v must be a vec.Vector3D value
// or a *vec.Vector3D (any other type panics at the type assertion).
func (m Matrix3x4) SetDiagonal(v vecTypes.Vector) matTypes.Matrix {
	var vecVal vec.Vector3D
	if p, ok := v.(*vec.Vector3D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector3D)
	}
	res := m
	res[0][0], res[1][1], res[2][2] = vecVal[0], vecVal[1], vecVal[2]
	return res
}
