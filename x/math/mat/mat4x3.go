package mat

import (
	"fmt"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Matrix4x3 is a 4x3 matrix of float32, held by value.
//
// A method that returns a matTypes.Matrix or a vecTypes.Vector returns the value boxed in the interface: one heap
// allocation when the caller keeps the result as an interface, which the signature forces, and none when the caller
// asserts it back to the concrete type at once: Add, Sub, Transpose, Mul, MulDiag, MulC, DivC, MulVec, MulVecT, Row,
// Col, Diagonal and Clone are inlined (Mul and MulDiag through a kernel that returns the concrete type), so the box
// stays on the caller's stack. None of them keeps its operands, whether a value, a pointer or a Matrix.
type Matrix4x3 [4][3]float32

var _ matTypes.Matrix = Matrix4x3{}

func (m Matrix4x3) Release() {
}

func (m Matrix4x3) View() matTypes.Matrix {
	return Matrix{
		[]float32{m[0][0], m[0][1], m[0][2]},
		[]float32{m[1][0], m[1][1], m[1][2]},
		[]float32{m[2][0], m[2][1], m[2][2]},
		[]float32{m[3][0], m[3][1], m[3][2]},
	}
}

func (m Matrix4x3) Rows() int { return 4 }
func (m Matrix4x3) Cols() int { return 3 }
func (m Matrix4x3) Rank() int {
	return rankSmall(4, 3, func(i, j int) float32 { return m[i][j] })
}
func (m Matrix4x3) IsContiguous() bool { return true }

func New4x3(arr ...float32) Matrix4x3 {
	var out Matrix4x3
	if len(arr) >= 12 {
		out[0][0], out[0][1], out[0][2] = arr[0], arr[1], arr[2]
		out[1][0], out[1][1], out[1][2] = arr[3], arr[4], arr[5]
		out[2][0], out[2][1], out[2][2] = arr[6], arr[7], arr[8]
		out[3][0], out[3][1], out[3][2] = arr[9], arr[10], arr[11]
	}
	return out
}

func (m Matrix4x3) CopyFrom(src matTypes.Matrix) {
	// noop
}

func (m Matrix4x3) Flat() []float32 {
	return []float32{
		m[0][0], m[0][1], m[0][2],
		m[1][0], m[1][1], m[1][2],
		m[2][0], m[2][1], m[2][2],
		m[3][0], m[3][1], m[3][2],
	}
}

func (m Matrix4x3) RotationX(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = 1, 0, 0
	res[1][0], res[1][1], res[1][2] = 0, c, -s
	res[2][0], res[2][1], res[2][2] = 0, s, c
	return res
}

func (m Matrix4x3) RotationY(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = c, 0, s
	res[1][0], res[1][1], res[1][2] = 0, 1, 0
	res[2][0], res[2][1], res[2][2] = -s, 0, c
	return res
}

func (m Matrix4x3) RotationZ(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = c, -s, 0
	res[1][0], res[1][1], res[1][2] = s, c, 0
	res[2][0], res[2][1], res[2][2] = 0, 0, 1
	return res
}

func (m Matrix4x3) Rotation2D(a float32) matTypes.Matrix {
	return m.RotationZ(a)
}

func (m Matrix4x3) Orientation(q vecTypes.Quaternion) matTypes.Matrix {
	rot := rotationFromQuaternion(q, "Matrix4x3.Orientation")
	res := m
	for i := 0; i < 3; i++ {
		res[i][0], res[i][1], res[i][2] = rot[i][0], rot[i][1], rot[i][2]
	}
	return res
}

// asMatrix4x3 is arg as a Matrix4x3: the value or the pointer; op names the method for the panic that refuses another
// type. The hot methods take a value with their own assertion and call this for anything else, so that what they
// do for a value is no more than an assertion; it is not inlined, so as not to weigh on them.
//
//go:noinline
func asMatrix4x3(arg matTypes.Matrix, op string) Matrix4x3 {
	switch v := arg.(type) {
	case Matrix4x3:
		return v
	case *Matrix4x3:
		return *v
	}
	panic(unsupportedMatrix(op, arg))
}

func (m Matrix4x3) Eye() matTypes.Matrix {
	return Matrix4x3{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}, {0, 0, 0}}
}

func (m Matrix4x3) Row(row int) vecTypes.Vector {
	if row < 0 || row >= 4 {
		panic(indexError{"Matrix4x3.Row", row})
	}
	return vec.Vector3D{m[row][0], m[row][1], m[row][2]}
}

func (m Matrix4x3) Col(col int, _ vecTypes.Vector) vecTypes.Vector {
	if col < 0 || col >= 3 {
		panic(indexError{"Matrix4x3.Col", col})
	}
	return vec.Vector4D{m[0][col], m[1][col], m[2][col], m[3][col]}
}

func (m Matrix4x3) SetRow(row int, v vecTypes.Vector) matTypes.Matrix {
	if row < 0 || row >= 4 {
		panic(fmt.Sprintf("Matrix4x3.SetRow: index %d out of range", row))
	}
	vecVal := v.(vec.Vector3D)
	res := m
	res[row][0], res[row][1], res[row][2] = vecVal[0], vecVal[1], vecVal[2]
	return res
}

func (m Matrix4x3) SetCol(col int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 3 {
		panic(fmt.Sprintf("Matrix4x3.SetCol: index %d out of range", col))
	}
	vecVal := v.(vec.Vector4D)
	res := m
	res[0][col], res[1][col], res[2][col], res[3][col] = vecVal[0], vecVal[1], vecVal[2], vecVal[3]
	return res
}

func (m Matrix4x3) SetColFromRow(col int, rowStart int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 3 {
		panic(fmt.Sprintf("Matrix4x3.SetColFromRow: column %d out of range", col))
	}
	if rowStart < 0 || rowStart > 3 {
		panic(fmt.Sprintf("Matrix4x3.SetColFromRow: rowStart %d out of range", rowStart))
	}
	vecVal := v.(vec.Vector4D)
	res := m
	for i := 0; i+rowStart < 4 && i < len(vecVal); i++ {
		res[rowStart+i][col] = vecVal[i]
	}
	return res
}

func (m Matrix4x3) Submatrix(row, col int, _ matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return m
	}
	panic("Matrix4x3.Submatrix: unsupported submatrix extraction")
}

func (m Matrix4x3) SetSubmatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return asMatrix4x3(m1, "Matrix4x3.SetSubmatrix")
	}
	panic("Matrix4x3.SetSubmatrix: unsupported placement")
}

func (m Matrix4x3) SetSubmatrixRaw(row, col, rows1, cols1 int, m1 ...float32) matTypes.Matrix {
	if row == 0 && col == 0 && rows1 == 3 && cols1 == 3 && len(m1) >= 9 {
		res := m
		for i := 0; i < 3; i++ {
			res[i][0], res[i][1], res[i][2] = m1[i*3], m1[i*3+1], m1[i*3+2]
		}
		return res
	}
	panic("Matrix4x3.SetSubmatrixRaw: unsupported parameters")
}

func (m Matrix4x3) Clone() matTypes.Matrix { return m }

func (m Matrix4x3) Transpose(m1 matTypes.Matrix) matTypes.Matrix {
	var src Matrix4x3
	switch v := m1.(type) {
	case Matrix4x3:
		src = v
	case *Matrix4x3:
		src = *v
	default:
		panic("mat: Matrix4x3.Transpose: operand must be Matrix4x3 or *Matrix4x3")
	}
	var res Matrix3x4
	for i := 0; i < 4; i++ {
		res[0][i] = src[i][0]
		res[1][i] = src[i][1]
		res[2][i] = src[i][2]
	}
	return res
}

func (m Matrix4x3) Add(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix4x3
	switch v := m1.(type) {
	case Matrix4x3:
		other = v
	case *Matrix4x3:
		other = *v
	default:
		panic("mat: Matrix4x3.Add: operand must be Matrix4x3 or *Matrix4x3")
	}
	res := m
	for i := 0; i < 4; i++ {
		res[i][0] += other[i][0]
		res[i][1] += other[i][1]
		res[i][2] += other[i][2]
	}
	return res
}

func (m Matrix4x3) Sub(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix4x3
	switch v := m1.(type) {
	case Matrix4x3:
		other = v
	case *Matrix4x3:
		other = *v
	default:
		panic("mat: Matrix4x3.Sub: operand must be Matrix4x3 or *Matrix4x3")
	}
	res := m
	for i := 0; i < 4; i++ {
		res[i][0] -= other[i][0]
		res[i][1] -= other[i][1]
		res[i][2] -= other[i][2]
	}
	return res
}

func (m Matrix4x3) MulC(c float32) matTypes.Matrix {
	res := m
	for i := 0; i < 4; i++ {
		res[i][0] *= c
		res[i][1] *= c
		res[i][2] *= c
	}
	return res
}

func (m Matrix4x3) DivC(c float32) matTypes.Matrix {
	if c == 0 {
		panic("Matrix4x3.DivC: divide by zero")
	}
	inv := 1 / c
	res := m
	for i := 0; i < 4; i++ {
		res[i][0] *= inv
		res[i][1] *= inv
		res[i][2] *= inv
	}
	return res
}

// Mul returns the Matrix4x3 a*b, for a Matrix4x3 a and a Matrix3x3 b (4x3 times 3x3), as Matrix3x4.Mul takes a
// Matrix3x4 and a Matrix4x4. The receiver is not used.
func (m Matrix4x3) Mul(a matTypes.Matrix, b matTypes.Matrix) matTypes.Matrix {
	var res Matrix4x3
	mul4x3(&res, a, b)
	return res
}

// mul4x3 writes Matrix4x3.Mul to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mul4x3(dst *Matrix4x3, a, b matTypes.Matrix) {
	left, ok := a.(Matrix4x3)
	if !ok {
		left = asMatrix4x3(a, "Matrix4x3.Mul.left")
	}
	right, ok := b.(Matrix3x3)
	if !ok {
		right = asMatrix3x3(b, "Matrix4x3.Mul.right")
	}
	dst[0][0] = left[0][0]*right[0][0] + left[0][1]*right[1][0] + left[0][2]*right[2][0]
	dst[0][1] = left[0][0]*right[0][1] + left[0][1]*right[1][1] + left[0][2]*right[2][1]
	dst[0][2] = left[0][0]*right[0][2] + left[0][1]*right[1][2] + left[0][2]*right[2][2]

	dst[1][0] = left[1][0]*right[0][0] + left[1][1]*right[1][0] + left[1][2]*right[2][0]
	dst[1][1] = left[1][0]*right[0][1] + left[1][1]*right[1][1] + left[1][2]*right[2][1]
	dst[1][2] = left[1][0]*right[0][2] + left[1][1]*right[1][2] + left[1][2]*right[2][2]

	dst[2][0] = left[2][0]*right[0][0] + left[2][1]*right[1][0] + left[2][2]*right[2][0]
	dst[2][1] = left[2][0]*right[0][1] + left[2][1]*right[1][1] + left[2][2]*right[2][1]
	dst[2][2] = left[2][0]*right[0][2] + left[2][1]*right[1][2] + left[2][2]*right[2][2]

	dst[3][0] = left[3][0]*right[0][0] + left[3][1]*right[1][0] + left[3][2]*right[2][0]
	dst[3][1] = left[3][0]*right[0][1] + left[3][1]*right[1][1] + left[3][2]*right[2][1]
	dst[3][2] = left[3][0]*right[0][2] + left[3][1]*right[1][2] + left[3][2]*right[2][2]
}

func (m Matrix4x3) MulDiag(a matTypes.Matrix, b vecTypes.Vector) matTypes.Matrix {
	var res Matrix4x3
	mulDiag4x3(&res, a, b)
	return res
}

// mulDiag4x3 writes Matrix4x3.MulDiag to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mulDiag4x3(dst *Matrix4x3, a matTypes.Matrix, b vecTypes.Vector) {
	src, ok := a.(Matrix4x3)
	if !ok {
		src = asMatrix4x3(a, "Matrix4x3.MulDiag")
	}
	diag := b.(vec.Vector3D)
	dst[0][0] = src[0][0] * diag[0]
	dst[0][1] = src[0][1] * diag[1]
	dst[0][2] = src[0][2] * diag[2]
	dst[1][0] = src[1][0] * diag[0]
	dst[1][1] = src[1][1] * diag[1]
	dst[1][2] = src[1][2] * diag[2]
	dst[2][0] = src[2][0] * diag[0]
	dst[2][1] = src[2][1] * diag[1]
	dst[2][2] = src[2][2] * diag[2]
	dst[3][0] = src[3][0] * diag[0]
	dst[3][1] = src[3][1] * diag[1]
	dst[3][2] = src[3][2] * diag[2]
}

func (m Matrix4x3) MulVec(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	vecVal := v.(vec.Vector3D)
	var res vec.Vector4D
	for i := 0; i < 4; i++ {
		res[i] = m[i][0]*vecVal[0] + m[i][1]*vecVal[1] + m[i][2]*vecVal[2]
	}
	return res
}

func (m Matrix4x3) MulVecT(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	vecVal := v.(vec.Vector4D)
	var res vec.Vector3D
	for j := 0; j < 3; j++ {
		res[j] = m[0][j]*vecVal[0] + m[1][j]*vecVal[1] + m[2][j]*vecVal[2] + m[3][j]*vecVal[3]
	}
	return res
}

func (m Matrix4x3) Det() float32 {
	panic("Matrix4x3.Det: undefined for non-square matrices")
}

func (m Matrix4x3) LU(matTypes.Matrix, matTypes.Matrix) {
	panic("Matrix4x3.LU: unsupported for rectangular matrices")
}

// Quaternion returns the quaternion of the upper-left 3x3 rotation block, as Matrix3x3.Quaternion
// does; the rest of the matrix is ignored.
func (m Matrix4x3) Quaternion() vecTypes.Quaternion {
	rot := Matrix3x3{
		{m[0][0], m[0][1], m[0][2]},
		{m[1][0], m[1][1], m[1][2]},
		{m[2][0], m[2][1], m[2][2]},
	}
	return rot.Quaternion()
}

func (m Matrix4x3) Cholesky(matTypes.Matrix) error {
	panic("Matrix4x3.Cholesky: unsupported for rectangular matrices")
}

func (m Matrix4x3) CholeskySolve(vecTypes.Vector, vecTypes.Vector) error {
	panic("Matrix4x3.CholeskySolve: unsupported for rectangular matrices")
}

func (m Matrix4x3) QRDecompose(*matTypes.QRResult) error {
	panic("Matrix4x3.QRDecompose: unsupported for rectangular matrices")
}

func (m Matrix4x3) QR(*matTypes.QRResult) error {
	panic("Matrix4x3.QR: unsupported for rectangular matrices")
}

func (m Matrix4x3) Inverse(matTypes.Matrix) error {
	panic("Matrix4x3.Inverse: unsupported for rectangular matrices")
}

func (m Matrix4x3) PseudoInverse(matTypes.Matrix) error {
	panic("Matrix4x3.PseudoInverse: unsupported for rectangular matrices")
}

func (m Matrix4x3) DampedLeastSquares(float32, matTypes.Matrix) error {
	panic("Matrix4x3.DampedLeastSquares: unsupported for rectangular matrices")
}

func (m Matrix4x3) SVD(*matTypes.SVDResult) error {
	panic("Matrix4x3.SVD: unsupported for rectangular matrices")
}

func (m Matrix4x3) GetCol(col int, _ vecTypes.Vector) vecTypes.Vector {
	return m.Col(col, nil)
}

func (m Matrix4x3) Diagonal(_ vecTypes.Vector) vecTypes.Vector {
	return vec.Vector3D{m[0][0], m[1][1], m[2][2]}
}

func (m Matrix4x3) SetDiagonal(v vecTypes.Vector) matTypes.Matrix {
	vecVal := v.(vec.Vector3D)
	res := m
	res[0][0], res[1][1], res[2][2] = vecVal[0], vecVal[1], vecVal[2]
	return res
}
