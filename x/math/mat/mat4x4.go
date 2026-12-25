package mat

import (
	"fmt"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Matrix4x4 is a 4x4 matrix of float32, held by value.
//
// A method that returns a matTypes.Matrix or a vecTypes.Vector returns the value boxed in the interface: one heap
// allocation when the caller keeps the result as an interface, which the signature forces, and none when the caller
// asserts it back to the concrete type at once: Add, Sub, Transpose, Mul, MulDiag, MulC, DivC, MulVec, MulVecT, Row,
// Col, Diagonal and Clone are inlined (Mul and MulDiag through a kernel that returns the concrete type), so the box
// stays on the caller's stack. None of them keeps its operands, whether a value, a pointer or a Matrix.
type Matrix4x4 [4][4]float32

var _ matTypes.Matrix = Matrix4x4{}

func (m Matrix4x4) Release() {
}

func (m Matrix4x4) View() matTypes.Matrix {
	return Matrix{
		[]float32{m[0][0], m[0][1], m[0][2], m[0][3]},
		[]float32{m[1][0], m[1][1], m[1][2], m[1][3]},
		[]float32{m[2][0], m[2][1], m[2][2], m[2][3]},
		[]float32{m[3][0], m[3][1], m[3][2], m[3][3]},
	}
}

func (m Matrix4x4) Rows() int { return 4 }
func (m Matrix4x4) Cols() int { return 4 }
func (m Matrix4x4) Rank() int {
	return rankSmall(4, 4, func(i, j int) float32 { return m[i][j] })
}
func (m Matrix4x4) IsContiguous() bool { return true }

func New4x4(arr ...float32) Matrix4x4 {
	var out Matrix4x4
	if len(arr) >= 16 {
		for i := 0; i < 4; i++ {
			out[i][0], out[i][1], out[i][2], out[i][3] = arr[i*4], arr[i*4+1], arr[i*4+2], arr[i*4+3]
		}
	}
	return out
}

func (m Matrix4x4) CopyFrom(src matTypes.Matrix) {
	// noop
}

func (m Matrix4x4) Flat() []float32 {
	var f [16]float32
	copy(f[0:4], m[0][:])
	copy(f[4:8], m[1][:])
	copy(f[8:12], m[2][:])
	copy(f[12:16], m[3][:])
	return f[:]
}

func (m Matrix4x4) RotationX(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = 1, 0, 0
	res[1][0], res[1][1], res[1][2] = 0, c, -s
	res[2][0], res[2][1], res[2][2] = 0, s, c
	return res
}

func (m Matrix4x4) RotationY(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = c, 0, s
	res[1][0], res[1][1], res[1][2] = 0, 1, 0
	res[2][0], res[2][1], res[2][2] = -s, 0, c
	return res
}

func (m Matrix4x4) RotationZ(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1], res[0][2] = c, -s, 0
	res[1][0], res[1][1], res[1][2] = s, c, 0
	res[2][0], res[2][1], res[2][2] = 0, 0, 1
	return res
}

func (m Matrix4x4) Rotation2D(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	res := m
	res[0][0], res[0][1] = c, -s
	res[1][0], res[1][1] = s, c
	return res
}

func (m Matrix4x4) Orientation(q vecTypes.Quaternion) matTypes.Matrix {
	rot := rotationFromQuaternion(q, "Matrix4x4.Orientation")
	res := m
	for i := 0; i < 3; i++ {
		res[i][0], res[i][1], res[i][2] = rot[i][0], rot[i][1], rot[i][2]
	}
	return res
}

// asMatrix4x4 is arg as a Matrix4x4: the value or the pointer; op names the method for the panic that refuses another
// type. The hot methods take a value with their own assertion and call this for anything else, so that what they
// do for a value is no more than an assertion; it is not inlined, so as not to weigh on them.
//
//go:noinline
func asMatrix4x4(arg matTypes.Matrix, op string) Matrix4x4 {
	switch v := arg.(type) {
	case Matrix4x4:
		return v
	case *Matrix4x4:
		return *v
	}
	panic(unsupportedMatrix(op, arg))
}

func (m Matrix4x4) Eye() matTypes.Matrix {
	return Matrix4x4{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}
}

func (m Matrix4x4) Row(row int) vecTypes.Vector {
	if row < 0 || row >= 4 {
		panic(indexError{"Matrix4x4.Row", row})
	}
	return vec.Vector4D{m[row][0], m[row][1], m[row][2], m[row][3]}
}

func (m Matrix4x4) Col(col int, _ vecTypes.Vector) vecTypes.Vector {
	if col < 0 || col >= 4 {
		panic(indexError{"Matrix4x4.Col", col})
	}
	return vec.Vector4D{m[0][col], m[1][col], m[2][col], m[3][col]}
}

func (m Matrix4x4) SetRow(row int, v vecTypes.Vector) matTypes.Matrix {
	if row < 0 || row >= 4 {
		panic(fmt.Sprintf("Matrix4x4.SetRow: index %d out of range", row))
	}
	vecVal := v.(vec.Vector4D)
	res := m
	res[row][0], res[row][1], res[row][2], res[row][3] = vecVal[0], vecVal[1], vecVal[2], vecVal[3]
	return res
}

func (m Matrix4x4) SetCol(col int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 4 {
		panic(fmt.Sprintf("Matrix4x4.SetCol: index %d out of range", col))
	}
	vecVal := v.(vec.Vector4D)
	res := m
	res[0][col], res[1][col], res[2][col], res[3][col] = vecVal[0], vecVal[1], vecVal[2], vecVal[3]
	return res
}

func (m Matrix4x4) SetColFromRow(col int, rowStart int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 4 {
		panic(fmt.Sprintf("Matrix4x4.SetColFromRow: column %d out of range", col))
	}
	if rowStart < 0 || rowStart > 3 {
		panic(fmt.Sprintf("Matrix4x4.SetColFromRow: rowStart %d out of range", rowStart))
	}
	vecVal := v.(vec.Vector4D)
	res := m
	for i := 0; i+rowStart < 4 && i < len(vecVal); i++ {
		res[rowStart+i][col] = vecVal[i]
	}
	return res
}

func (m Matrix4x4) Diagonal(_ vecTypes.Vector) vecTypes.Vector {
	return vec.Vector4D{m[0][0], m[1][1], m[2][2], m[3][3]}
}

func (m Matrix4x4) SetDiagonal(v vecTypes.Vector) matTypes.Matrix {
	vecVal := v.(vec.Vector4D)
	res := m
	res[0][0], res[1][1], res[2][2], res[3][3] = vecVal[0], vecVal[1], vecVal[2], vecVal[3]
	return res
}

func FromDiagonal4x4(d0, d1, d2, d3 float32) Matrix4x4 {
	return Matrix4x4{{d0, 0, 0, 0}, {0, d1, 0, 0}, {0, 0, d2, 0}, {0, 0, 0, d3}}
}

func FromVector4x4(v vec.Vector4D) Matrix4x4 {
	return Matrix4x4{{v[0], 0, 0, 0}, {0, v[1], 0, 0}, {0, 0, v[2], 0}, {0, 0, 0, v[3]}}
}

func (m Matrix4x4) Submatrix(row, col int, _ matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return m
	}
	panic("Matrix4x4.Submatrix: unsupported submatrix extraction")
}

func (m Matrix4x4) SetSubmatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return asMatrix4x4(m1, "Matrix4x4.SetSubmatrix")
	}
	panic("Matrix4x4.SetSubmatrix: unsupported submatrix placement")
}

func (m Matrix4x4) SetSubmatrixRaw(row, col, rows1, cols1 int, m1 ...float32) matTypes.Matrix {
	if row == 0 && col == 0 && rows1 == 4 && cols1 == 4 && len(m1) >= 16 {
		return New4x4(m1...)
	}
	panic("Matrix4x4.SetSubmatrixRaw: unsupported parameters")
}

func (m Matrix4x4) Clone() matTypes.Matrix { return m }

func (m Matrix4x4) Transpose(m1 matTypes.Matrix) matTypes.Matrix {
	var src Matrix4x4
	switch v := m1.(type) {
	case Matrix4x4:
		src = v
	case *Matrix4x4:
		src = *v
	default:
		panic("mat: Matrix4x4.Transpose: operand must be Matrix4x4 or *Matrix4x4")
	}
	var res Matrix4x4
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			res[j][i] = src[i][j]
		}
	}
	return res
}

func (m Matrix4x4) Add(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix4x4
	switch v := m1.(type) {
	case Matrix4x4:
		other = v
	case *Matrix4x4:
		other = *v
	default:
		panic("mat: Matrix4x4.Add: operand must be Matrix4x4 or *Matrix4x4")
	}
	res := m
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			res[i][j] += other[i][j]
		}
	}
	return res
}

func (m Matrix4x4) Sub(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix4x4
	switch v := m1.(type) {
	case Matrix4x4:
		other = v
	case *Matrix4x4:
		other = *v
	default:
		panic("mat: Matrix4x4.Sub: operand must be Matrix4x4 or *Matrix4x4")
	}
	res := m
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			res[i][j] -= other[i][j]
		}
	}
	return res
}

func (m Matrix4x4) MulC(c float32) matTypes.Matrix {
	res := m
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			res[i][j] *= c
		}
	}
	return res
}

func (m Matrix4x4) DivC(c float32) matTypes.Matrix {
	if c == 0 {
		panic("Matrix4x4.DivC: divide by zero")
	}
	inv := 1 / c
	res := m
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			res[i][j] *= inv
		}
	}
	return res
}

func (m Matrix4x4) Mul(a matTypes.Matrix, b matTypes.Matrix) matTypes.Matrix {
	var res Matrix4x4
	mul4x4(&res, a, b)
	return res
}

// mul4x4 writes Matrix4x4.Mul to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mul4x4(dst *Matrix4x4, a, b matTypes.Matrix) {
	left, ok := a.(Matrix4x4)
	if !ok {
		left = asMatrix4x4(a, "Matrix4x4.Mul.left")
	}
	right, ok := b.(Matrix4x4)
	if !ok {
		right = asMatrix4x4(b, "Matrix4x4.Mul.right")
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

	dst[3][0] = left[3][0]*right[0][0] + left[3][1]*right[1][0] + left[3][2]*right[2][0] + left[3][3]*right[3][0]
	dst[3][1] = left[3][0]*right[0][1] + left[3][1]*right[1][1] + left[3][2]*right[2][1] + left[3][3]*right[3][1]
	dst[3][2] = left[3][0]*right[0][2] + left[3][1]*right[1][2] + left[3][2]*right[2][2] + left[3][3]*right[3][2]
	dst[3][3] = left[3][0]*right[0][3] + left[3][1]*right[1][3] + left[3][2]*right[2][3] + left[3][3]*right[3][3]
}

func (m Matrix4x4) MulDiag(a matTypes.Matrix, b vecTypes.Vector) matTypes.Matrix {
	var res Matrix4x4
	mulDiag4x4(&res, a, b)
	return res
}

// mulDiag4x4 writes Matrix4x4.MulDiag to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mulDiag4x4(dst *Matrix4x4, a matTypes.Matrix, b vecTypes.Vector) {
	src, ok := a.(Matrix4x4)
	if !ok {
		src = asMatrix4x4(a, "Matrix4x4.MulDiag")
	}
	diag := b.(vec.Vector4D)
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
	dst[3][0] = src[3][0] * diag[0]
	dst[3][1] = src[3][1] * diag[1]
	dst[3][2] = src[3][2] * diag[2]
	dst[3][3] = src[3][3] * diag[3]
}

func (m Matrix4x4) MulVec(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	vecVal := v.(vec.Vector4D)
	var res vec.Vector4D
	for i := 0; i < 4; i++ {
		res[i] = m[i][0]*vecVal[0] + m[i][1]*vecVal[1] + m[i][2]*vecVal[2] + m[i][3]*vecVal[3]
	}
	return res
}

func (m Matrix4x4) MulVecT(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	vecVal := v.(vec.Vector4D)
	var res vec.Vector4D
	for j := 0; j < 4; j++ {
		res[j] = m[0][j]*vecVal[0] + m[1][j]*vecVal[1] + m[2][j]*vecVal[2] + m[3][j]*vecVal[3]
	}
	return res
}

func (m Matrix4x4) Det() float32 {
	data := [4][4]float32{}
	for i := 0; i < 4; i++ {
		copy(data[i][:], m[i][:])
	}
	det := float32(1)
	sign := float32(1)
	for i := 0; i < 4; i++ {
		pivot := i
		maxVal := math32.Abs(data[i][i])
		for r := i + 1; r < 4; r++ {
			if v := math32.Abs(data[r][i]); v > maxVal {
				maxVal = v
				pivot = r
			}
		}
		if maxVal == 0 {
			return 0
		}
		if pivot != i {
			data[i], data[pivot] = data[pivot], data[i]
			sign = -sign
		}
		pivotVal := data[i][i]
		det *= pivotVal
		invPivot := 1 / pivotVal
		for r := i + 1; r < 4; r++ {
			factor := data[r][i] * invPivot
			for c := i + 1; c < 4; c++ {
				data[r][c] -= factor * data[i][c]
			}
		}
	}
	return det * sign
}

func (m Matrix4x4) LU(L, U matTypes.Matrix) {
	lMat, ok := L.(*Matrix4x4)
	if !ok {
		panic("Matrix4x4.LU: destination L must be *Matrix4x4")
	}
	uMat, ok := U.(*Matrix4x4)
	if !ok {
		panic("Matrix4x4.LU: destination U must be *Matrix4x4")
	}
	for i := 0; i < 4; i++ {
		for k := i; k < 4; k++ {
			sum := float32(0)
			for j := 0; j < i; j++ {
				sum += lMat[i][j] * uMat[j][k]
			}
			uMat[i][k] = m[i][k] - sum
		}
		for k := i; k < 4; k++ {
			if i == k {
				lMat[i][i] = 1
			} else {
				sum := float32(0)
				for j := 0; j < i; j++ {
					sum += lMat[k][j] * uMat[j][i]
				}
				lMat[k][i] = (m[k][i] - sum) / uMat[i][i]
			}
		}
	}
}

// Quaternion returns the quaternion of the upper-left 3x3 rotation block, as Matrix3x3.Quaternion
// does; the rest of the matrix is ignored.
func (m Matrix4x4) Quaternion() vecTypes.Quaternion {
	rot := Matrix3x3{
		{m[0][0], m[0][1], m[0][2]},
		{m[1][0], m[1][1], m[1][2]},
		{m[2][0], m[2][1], m[2][2]},
	}
	return rot.Quaternion()
}

func (m Matrix4x4) Cholesky(matTypes.Matrix) error {
	panic("Matrix4x4.Cholesky: unsupported in fixed matrix implementation")
}

func (m Matrix4x4) CholeskySolve(vecTypes.Vector, vecTypes.Vector) error {
	panic("Matrix4x4.CholeskySolve: unsupported in fixed matrix implementation")
}

func (m Matrix4x4) QRDecompose(*matTypes.QRResult) error {
	panic("Matrix4x4.QRDecompose: unsupported in fixed matrix implementation")
}

func (m Matrix4x4) QR(*matTypes.QRResult) error {
	panic("Matrix4x4.QR: unsupported in fixed matrix implementation")
}

func (m Matrix4x4) PseudoInverse(matTypes.Matrix) error {
	panic("Matrix4x4.PseudoInverse: unsupported in fixed matrix implementation")
}

func (m Matrix4x4) DampedLeastSquares(float32, matTypes.Matrix) error {
	panic("Matrix4x4.DampedLeastSquares: unsupported in fixed matrix implementation")
}

func (m Matrix4x4) SVD(*matTypes.SVDResult) error {
	panic("Matrix4x4.SVD: unsupported in fixed matrix implementation")
}

func (m Matrix4x4) GetCol(col int, _ vecTypes.Vector) vecTypes.Vector {
	return m.Col(col, nil)
}
