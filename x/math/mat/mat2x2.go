package mat

import (
	"fmt"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Matrix2x2 is a 2x2 matrix of float32, held by value.
//
// A method that returns a matTypes.Matrix or a vecTypes.Vector returns the value boxed in the interface: one heap
// allocation when the caller keeps the result as an interface, which the signature forces, and none when the caller
// asserts it back to the concrete type at once: Add, Sub, Transpose, Mul, MulDiag, MulC, DivC, MulVec, MulVecT, Row,
// Col, Diagonal and Clone are inlined (Mul and MulDiag through a kernel that returns the concrete type), so the box
// stays on the caller's stack. None of them keeps its operands, whether a value, a pointer or a Matrix.
type Matrix2x2 [2][2]float32

var _ matTypes.Matrix = Matrix2x2{}

// asMatrix2x2 is arg as a Matrix2x2: the value or the pointer; op names the method for the panic that refuses another
// type. It is not inlined, so as not to weigh on the methods that call it, and it does not let arg escape.
//
//go:noinline
func asMatrix2x2(arg matTypes.Matrix, op string) Matrix2x2 {
	switch v := arg.(type) {
	case Matrix2x2:
		return v
	case *Matrix2x2:
		return *v
	}
	panic(unsupportedMatrix("Matrix2x2."+op, arg))
}

// Release does nothing: a Matrix2x2 holds its elements by value and owns nothing to give back.
func (m Matrix2x2) Release() {
}

// View returns a slice-backed Matrix holding a copy of m's elements (it allocates); writing to the result does not
// change m.
func (m Matrix2x2) View() matTypes.Matrix {
	return Matrix{
		[]float32{m[0][0], m[0][1]},
		[]float32{m[1][0], m[1][1]},
	}
}

// Rows returns 2, the fixed number of rows.
func (m Matrix2x2) Rows() int { return 2 }

// Cols returns 2, the fixed number of columns.
func (m Matrix2x2) Cols() int { return 2 }

// Rank returns 0 for the zero matrix, 1 when one row is zero or the determinant is exactly 0, and 2 otherwise. The
// tests are exact, with no tolerance.
func (m Matrix2x2) Rank() int {
	if m[0][0] == 0 && m[0][1] == 0 {
		if m[1][0] == 0 && m[1][1] == 0 {
			return 0
		}
		return 1
	}
	if m[1][0] == 0 && m[1][1] == 0 {
		return 1
	}
	if m.Det() == 0 {
		return 1
	}
	return 2
}

// CopyFrom does nothing: m is a value, so a method cannot change the caller's matrix. Use SetSubmatrix(0, 0, src),
// which returns the new value.
func (m Matrix2x2) CopyFrom(src matTypes.Matrix) {
	// noop
}

// IsContiguous reports true: the elements form one array.
func (m Matrix2x2) IsContiguous() bool { return true }

// New2x2 returns the Matrix2x2 of the first 4 values of arr in row-major order. With fewer than 4 values the result is
// all zeros, without a panic; extra values are ignored.
func New2x2(arr ...float32) Matrix2x2 {
	var out Matrix2x2
	if len(arr) >= 4 {
		out[0][0], out[0][1] = arr[0], arr[1]
		out[1][0], out[1][1] = arr[2], arr[3]
	}
	return out
}

// Flat returns the 4 elements in row-major order as a new slice; writing to it does not change m.
func (m Matrix2x2) Flat() []float32 {
	return []float32{m[0][0], m[0][1], m[1][0], m[1][1]}
}

// Rotation2D returns the counter-clockwise rotation by a radians, {{cos a, -sin a}, {sin a, cos a}}. The receiver's
// elements are not used.
func (m Matrix2x2) Rotation2D(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return Matrix2x2{{c, -s}, {s, c}}
}

// Eye returns the 2x2 identity matrix; the receiver's elements are not used.
func (m Matrix2x2) Eye() matTypes.Matrix {
	return Matrix2x2{{1, 0}, {0, 1}}
}

// Row returns row i as a vec.Vector2D copy. It panics with an index error if row is outside [0, 2).
func (m Matrix2x2) Row(row int) vecTypes.Vector {
	if row < 0 || row >= 2 {
		panic(indexError{"Matrix2x2.Row", row})
	}
	return vec.Vector2D{m[row][0], m[row][1]}
}

// Col returns column col as a vec.Vector2D copy; the vector argument is ignored. It panics with an index error if col
// is outside [0, 2).
func (m Matrix2x2) Col(col int, _ vecTypes.Vector) vecTypes.Vector {
	if col < 0 || col >= 2 {
		panic(indexError{"Matrix2x2.Col", col})
	}
	return vec.Vector2D{m[0][col], m[1][col]}
}

// SetRow returns a copy of m with row row replaced by v; m is unchanged. v must be a vec.Vector2D value or a
// *vec.Vector2D: any other type panics at the type assertion. It panics if row is outside [0, 2).
func (m Matrix2x2) SetRow(row int, v vecTypes.Vector) matTypes.Matrix {
	if row < 0 || row >= 2 {
		panic(fmt.Sprintf("Matrix2x2.SetRow: index %d out of range", row))
	}
	var vecVal vec.Vector2D
	if p, ok := v.(*vec.Vector2D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector2D)
	}
	res := m
	res[row][0], res[row][1] = vecVal[0], vecVal[1]
	return res
}

// SetCol returns a copy of m with column col replaced by v; m is unchanged. v must be a vec.Vector2D value or a
// *vec.Vector2D: any other type panics at the type assertion. It panics if col is outside [0, 2).
func (m Matrix2x2) SetCol(col int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 2 {
		panic(fmt.Sprintf("Matrix2x2.SetCol: index %d out of range", col))
	}
	var vecVal vec.Vector2D
	if p, ok := v.(*vec.Vector2D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector2D)
	}
	res := m
	res[0][col], res[1][col] = vecVal[0], vecVal[1]
	return res
}

// SetColFromRow returns a copy of m in which v[i] is written to element [rowStart+i][col], for as long as the row
// exists; the rest of m is kept and m is unchanged. v must be a vec.Vector2D value or a *vec.Vector2D (any other type
// panics at the type assertion). It panics if col is outside [0, 2) or rowStart outside [0, 2).
func (m Matrix2x2) SetColFromRow(col int, rowStart int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 2 {
		panic(fmt.Sprintf("Matrix2x2.SetColFromRow: column %d out of range", col))
	}
	if rowStart < 0 || rowStart > 1 {
		panic(fmt.Sprintf("Matrix2x2.SetColFromRow: rowStart %d out of range", rowStart))
	}
	var vecVal vec.Vector2D
	if p, ok := v.(*vec.Vector2D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector2D)
	}
	res := m
	for i := 0; i+rowStart < 2 && i < len(vecVal); i++ {
		res[rowStart+i][col] = vecVal[i]
	}
	return res
}

// GetCol returns column col as a vec.Vector2D copy, like Col; the vector argument is ignored. It panics with an index
// error if col is outside [0, 2).
func (m Matrix2x2) GetCol(col int, _ vecTypes.Vector) vecTypes.Vector {
	if col < 0 || col >= 2 {
		panic(indexError{"Matrix2x2.GetCol", col})
	}
	return vec.Vector2D{m[0][col], m[1][col]}
}

// Diagonal returns the main diagonal as a vec.Vector2D copy; the vector argument is ignored.
func (m Matrix2x2) Diagonal(_ vecTypes.Vector) vecTypes.Vector {
	return vec.Vector2D{m[0][0], m[1][1]}
}

// SetDiagonal returns a copy of m with its main diagonal replaced by v; m is unchanged. v must be a vec.Vector2D value
// or a *vec.Vector2D (any other type panics at the type assertion).
func (m Matrix2x2) SetDiagonal(v vecTypes.Vector) matTypes.Matrix {
	var vecVal vec.Vector2D
	if p, ok := v.(*vec.Vector2D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector2D)
	}
	res := m
	res[0][0], res[1][1] = vecVal[0], vecVal[1]
	return res
}

// Submatrix returns m itself when row and col are both 0 and panics for any other position: a fixed-size matrix has no
// smaller submatrix to give. The destination argument is ignored.
func (m Matrix2x2) Submatrix(row, col int, _ matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return m
	}
	panic("Matrix2x2.Submatrix: unsupported submatrix dimensions")
}

// SetSubmatrix returns m1 as a Matrix2x2 when row and col are both 0, that is, it replaces the whole matrix; m1 may be
// a Matrix2x2 or a *Matrix2x2, anything else panics. It panics for any other placement.
func (m Matrix2x2) SetSubmatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return asMatrix2x2(m1, "SetSubmatrix")
	}
	panic("Matrix2x2.SetSubmatrix: unsupported submatrix placement")
}

// SetSubmatrixRaw returns the Matrix2x2 of the first 4 values of m1 in row-major order, as New2x2 does, when row and
// col are 0, rows1 and cols1 are 2 and m1 has at least 4 values. It panics for any other block or placement.
func (m Matrix2x2) SetSubmatrixRaw(row, col, rows1, cols1 int, m1 ...float32) matTypes.Matrix {
	if rows1 == 2 && cols1 == 2 && row == 0 && col == 0 && len(m1) >= 4 {
		return Matrix2x2{{m1[0], m1[1]}, {m1[2], m1[3]}}
	}
	panic("Matrix2x2.SetSubmatrixRaw: unsupported parameters")
}

// Clone returns m: as a value, it is its own copy.
func (m Matrix2x2) Clone() matTypes.Matrix {
	return m
}

// Transpose returns the Matrix2x2 transpose of m1, a Matrix2x2 or a *Matrix2x2; any other type panics. The receiver's
// elements are not used.
func (m Matrix2x2) Transpose(m1 matTypes.Matrix) matTypes.Matrix {
	var src Matrix2x2
	switch v := m1.(type) {
	case Matrix2x2:
		src = v
	case *Matrix2x2:
		src = *v
	default:
		panic("mat: Matrix2x2.Transpose: operand must be Matrix2x2 or *Matrix2x2")
	}
	return Matrix2x2{{src[0][0], src[1][0]}, {src[0][1], src[1][1]}}
}

// Add returns the element-wise sum m + m1 as a new value; m1 must be a Matrix2x2 or a *Matrix2x2, anything else
// panics. Neither operand is changed.
func (m Matrix2x2) Add(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix2x2
	switch v := m1.(type) {
	case Matrix2x2:
		other = v
	case *Matrix2x2:
		other = *v
	default:
		panic("mat: Matrix2x2.Add: operand must be Matrix2x2 or *Matrix2x2")
	}
	return Matrix2x2{{m[0][0] + other[0][0], m[0][1] + other[0][1]}, {m[1][0] + other[1][0], m[1][1] + other[1][1]}}
}

// Sub returns the element-wise difference m - m1 as a new value; m1 must be a Matrix2x2 or a *Matrix2x2, anything else
// panics. Neither operand is changed.
func (m Matrix2x2) Sub(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix2x2
	switch v := m1.(type) {
	case Matrix2x2:
		other = v
	case *Matrix2x2:
		other = *v
	default:
		panic("mat: Matrix2x2.Sub: operand must be Matrix2x2 or *Matrix2x2")
	}
	return Matrix2x2{{m[0][0] - other[0][0], m[0][1] - other[0][1]}, {m[1][0] - other[1][0], m[1][1] - other[1][1]}}
}

// MulC returns m with every element multiplied by c; m is unchanged.
func (m Matrix2x2) MulC(c float32) matTypes.Matrix {
	return Matrix2x2{{m[0][0] * c, m[0][1] * c}, {m[1][0] * c, m[1][1] * c}}
}

// DivC returns m with every element multiplied by 1/c, the reciprocal being computed once; m is unchanged. It panics
// if c is 0.
func (m Matrix2x2) DivC(c float32) matTypes.Matrix {
	if c == 0 {
		panic("Matrix2x2.DivC: divide by zero")
	}
	inv := 1 / c
	return Matrix2x2{{m[0][0] * inv, m[0][1] * inv}, {m[1][0] * inv, m[1][1] * inv}}
}

// Mul returns the product a*b, a Matrix2x2 and a Matrix2x2 (value or pointer, anything else panics). The receiver's
// elements are not used.
func (m Matrix2x2) Mul(a matTypes.Matrix, b matTypes.Matrix) matTypes.Matrix {
	var res Matrix2x2
	mul2x2(&res, a, b)
	return res
}

// mul2x2 writes Matrix2x2.Mul to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mul2x2(dst *Matrix2x2, a, b matTypes.Matrix) {
	left, ok := a.(Matrix2x2)
	if !ok {
		left = asMatrix2x2(a, "Mul.left")
	}
	right, ok := b.(Matrix2x2)
	if !ok {
		right = asMatrix2x2(b, "Mul.right")
	}
	*dst = Matrix2x2{
		{
			left[0][0]*right[0][0] + left[0][1]*right[1][0],
			left[0][0]*right[0][1] + left[0][1]*right[1][1],
		},
		{
			left[1][0]*right[0][0] + left[1][1]*right[1][0],
			left[1][0]*right[0][1] + left[1][1]*right[1][1],
		},
	}
}

// MulDiag returns a with its column j multiplied by b[j], that is a*diag(b); a is a Matrix2x2 (value or pointer) and b
// a vec.Vector2D value or a *vec.Vector2D, anything else panics. The receiver's elements are not used.
func (m Matrix2x2) MulDiag(a matTypes.Matrix, b vecTypes.Vector) matTypes.Matrix {
	var res Matrix2x2
	mulDiag2x2(&res, a, b)
	return res
}

// mulDiag2x2 writes Matrix2x2.MulDiag to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mulDiag2x2(dst *Matrix2x2, a matTypes.Matrix, b vecTypes.Vector) {
	src, ok := a.(Matrix2x2)
	if !ok {
		src = asMatrix2x2(a, "MulDiag")
	}
	var diag vec.Vector2D
	if p, ok := b.(*vec.Vector2D); ok {
		diag = *p
	} else {
		diag = b.(vec.Vector2D)
	}
	*dst = Matrix2x2{
		{src[0][0] * diag[0], src[0][1] * diag[1]},
		{src[1][0] * diag[0], src[1][1] * diag[1]},
	}
}

// MulVec returns m*v as a vec.Vector2D; v must be a vec.Vector2D value or a *vec.Vector2D, anything else panics. The
// destination argument is ignored.
func (m Matrix2x2) MulVec(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	var x0, x1 float32
	if p, ok := v.(*vec.Vector2D); ok {
		x0, x1 = p[0], p[1]
	} else {
		vecVal := v.(vec.Vector2D)
		x0, x1 = vecVal[0], vecVal[1]
	}
	return vec.Vector2D{
		m[0][0]*x0 + m[0][1]*x1,
		m[1][0]*x0 + m[1][1]*x1,
	}
}

// MulVecT returns the transpose of m times v, mᵀ*v, as a vec.Vector2D; v must be a vec.Vector2D value or a
// *vec.Vector2D, anything else panics. The destination argument is ignored.
func (m Matrix2x2) MulVecT(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	var x0, x1 float32
	if p, ok := v.(*vec.Vector2D); ok {
		x0, x1 = p[0], p[1]
	} else {
		vecVal := v.(vec.Vector2D)
		x0, x1 = vecVal[0], vecVal[1]
	}
	return vec.Vector2D{
		m[0][0]*x0 + m[1][0]*x1,
		m[0][1]*x0 + m[1][1]*x1,
	}
}

// Det returns the determinant, m[0][0]*m[1][1] - m[0][1]*m[1][0].
func (m Matrix2x2) Det() float32 {
	return m[0][0]*m[1][1] - m[0][1]*m[1][0]
}

// LU always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) LU(_, _ matTypes.Matrix) {
	panic("Matrix2x2.LU: not supported in fixed matrix implementation")
}

// Cholesky always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) Cholesky(matTypes.Matrix) error {
	panic("Matrix2x2.Cholesky: not supported in fixed matrix implementation")
}

// CholeskySolve always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) CholeskySolve(vecTypes.Vector, vecTypes.Vector) error {
	panic("Matrix2x2.CholeskySolve: not supported in fixed matrix implementation")
}

// QRDecompose always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) QRDecompose(*matTypes.QRResult) error {
	panic("Matrix2x2.QRDecompose: not supported in fixed matrix implementation")
}

// QR always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) QR(*matTypes.QRResult) error {
	panic("Matrix2x2.QR: not supported in fixed matrix implementation")
}

// PseudoInverse always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) PseudoInverse(matTypes.Matrix) error {
	panic("Matrix2x2.PseudoInverse: not supported in fixed matrix implementation")
}

// DampedLeastSquares always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) DampedLeastSquares(float32, matTypes.Matrix) error {
	panic("Matrix2x2.DampedLeastSquares: not supported in fixed matrix implementation")
}

// SVD always panics: the fixed-size Matrix2x2 does not implement it; use the slice-backed Matrix.
func (m Matrix2x2) SVD(*matTypes.SVDResult) error {
	panic("Matrix2x2.SVD: not supported in fixed matrix implementation")
}

// RotationX always panics: a 2x2 matrix has no axis to rotate about; use Rotation2D.
func (m Matrix2x2) RotationX(float32) matTypes.Matrix {
	panic("Matrix2x2.RotationX: unsupported operation")
}

// RotationY always panics: a 2x2 matrix has no axis to rotate about; use Rotation2D.
func (m Matrix2x2) RotationY(float32) matTypes.Matrix {
	panic("Matrix2x2.RotationY: unsupported operation")
}

// RotationZ always panics: a 2x2 matrix has no axis to rotate about; use Rotation2D.
func (m Matrix2x2) RotationZ(float32) matTypes.Matrix {
	panic("Matrix2x2.RotationZ: unsupported operation")
}

// Orientation always panics: a quaternion is a 3D rotation and does not fit a 2x2 matrix.
func (m Matrix2x2) Orientation(vecTypes.Quaternion) matTypes.Matrix {
	panic("Matrix2x2.Orientation: unsupported operation")
}

// Quaternion always panics: a quaternion is a 3D rotation and does not fit a 2x2 matrix.
func (m Matrix2x2) Quaternion() vecTypes.Quaternion {
	panic("Matrix2x2.Quaternion: unsupported operation")
}
