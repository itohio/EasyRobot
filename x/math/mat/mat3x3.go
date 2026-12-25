package mat

import (
	"fmt"
	"reflect"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Matrix3x3 is a 3x3 matrix of float32, held by value.
//
// A method that returns a matTypes.Matrix or a vecTypes.Vector returns the value boxed in the interface: one heap
// allocation when the caller keeps the result as an interface, which the signature forces, and none when the caller
// asserts it back to the concrete type at once: Add, Sub, Transpose, Mul, MulDiag, MulC, DivC, MulVec, MulVecT, Row,
// Col, Diagonal and Clone are inlined (Mul and MulDiag through a kernel that returns the concrete type), so the box
// stays on the caller's stack. None of them keeps its operands, whether a value, a pointer or a Matrix.
type Matrix3x3 [3][3]float32

var _ matTypes.Matrix = Matrix3x3{}

// indexError is the panic value of a row or column index out of range of a fixed-size matrix. It is a value that
// formats its text only when it is read, so that the check in Row and Col is small enough for them to be inlined
// into their callers, where the vector they return need not be allocated.
type indexError struct {
	op    string
	index int
}

func (e indexError) Error() string {
	return e.op + ": index " + itoa(e.index) + " out of range"
}

// itoa is the decimal text of n, without fmt or strconv, which a program that does not otherwise use them would
// have to link for the sake of a panic message.
func itoa(n int) string {
	if n == 0 {
		return "0"
	}
	var buf [20]byte
	i := len(buf)
	neg := n < 0
	u := uint64(n)
	if neg {
		u = -u
	}
	for u > 0 {
		i--
		buf[i] = byte('0' + u%10)
		u /= 10
	}
	if neg {
		i--
		buf[i] = '-'
	}
	return string(buf[i:])
}

// unsupportedMatrix is the panic text of the as<Type> helpers for an argument of another type. It is a function of its
// own so that the as<Type> helpers stay small; they are marked noinline so as not to weigh on the methods that call them.
//
// arg is only looked at for its type, by reflect.TypeOf, which does not make it escape: formatting it with %T would,
// and then a caller that passes a matrix value would have it moved to the heap at every call, for a panic that
// does not happen.
//
//go:noinline
func unsupportedMatrix(op string, arg matTypes.Matrix) string {
	return op + ": unsupported matrix type " + typeName(arg)
}

// typeName is the type of arg as %T formats it, "<nil>" for nil, and without making arg escape.
func typeName(arg matTypes.Matrix) string {
	if arg == nil {
		return "<nil>"
	}
	return reflect.TypeOf(arg).String()
}

// asMatrix3x3 is arg as a Matrix3x3: the value or the pointer; op names the method for the panic that refuses another
// type. The hot methods take a value with their own assertion and call this for anything else, so that what they
// do for a value is no more than an assertion; it is not inlined, so as not to weigh on them.
//
//go:noinline
func asMatrix3x3(arg matTypes.Matrix, op string) Matrix3x3 {
	switch v := arg.(type) {
	case Matrix3x3:
		return v
	case *Matrix3x3:
		return *v
	}
	panic(unsupportedMatrix(op, arg))
}

// Release does nothing: a Matrix3x3 holds its elements by value and owns nothing to give back.
func (m Matrix3x3) Release() {
}

// View returns a slice-backed Matrix holding a copy of m's elements (it allocates); writing to the result does not
// change m.
func (m Matrix3x3) View() matTypes.Matrix {
	return Matrix{
		[]float32{m[0][0], m[0][1], m[0][2]},
		[]float32{m[1][0], m[1][1], m[1][2]},
		[]float32{m[2][0], m[2][1], m[2][2]},
	}
}

// Rows returns 3, the fixed number of rows.
func (m Matrix3x3) Rows() int { return 3 }

// Cols returns 3, the fixed number of columns.
func (m Matrix3x3) Cols() int { return 3 }

// Rank returns the rank by Gaussian elimination with partial pivoting on a copy; pivots with absolute value <= 1e-6
// count as zero (as Matrix.Rank).
func (m Matrix3x3) Rank() int {
	return rankSmall(3, 3, func(i, j int) float32 { return m[i][j] })
}

// IsContiguous reports true: the elements form one array.
func (m Matrix3x3) IsContiguous() bool { return true }

// New3x3 returns the Matrix3x3 of the first 9 values of arr in row-major order. With fewer than 9 values the result is
// all zeros, without a panic; extra values are ignored.
func New3x3(arr ...float32) Matrix3x3 {
	var out Matrix3x3
	if len(arr) >= 9 {
		out[0][0], out[0][1], out[0][2] = arr[0], arr[1], arr[2]
		out[1][0], out[1][1], out[1][2] = arr[3], arr[4], arr[5]
		out[2][0], out[2][1], out[2][2] = arr[6], arr[7], arr[8]
	}
	return out
}

// Flat returns the 9 elements in row-major order as a new slice; writing to it does not change m.
func (m Matrix3x3) Flat() []float32 {
	return []float32{
		m[0][0], m[0][1], m[0][2],
		m[1][0], m[1][1], m[1][2],
		m[2][0], m[2][1], m[2][2],
	}
}

// RotationX returns the rotation about the X axis by a radians, {{1, 0, 0}, {0, cos a, -sin a}, {0, sin a, cos a}}.
// The receiver's elements are not used.
func (m Matrix3x3) RotationX(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return Matrix3x3{{1, 0, 0}, {0, c, -s}, {0, s, c}}
}

// RotationY returns the rotation about the Y axis by a radians, {{cos a, 0, sin a}, {0, 1, 0}, {-sin a, 0, cos a}}.
// The receiver's elements are not used.
func (m Matrix3x3) RotationY(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return Matrix3x3{{c, 0, s}, {0, 1, 0}, {-s, 0, c}}
}

// RotationZ returns the rotation about the Z axis by a radians, {{cos a, -sin a, 0}, {sin a, cos a, 0}, {0, 0, 1}}.
// The receiver's elements are not used.
func (m Matrix3x3) RotationZ(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return Matrix3x3{{c, -s, 0}, {s, c, 0}, {0, 0, 1}}
}

// Rotation2D is RotationZ(a): the rotation by a radians in the XY plane, counter-clockwise.
func (m Matrix3x3) Rotation2D(a float32) matTypes.Matrix {
	return m.RotationZ(a)
}

// Orientation returns the rotation matrix of the quaternion q (x, y, z, w). q is read through its XYZW components, so
// any 4-component quaternion type works; a nil q or another length panics. q is not normalised: a quaternion that is
// not a unit gives a matrix that is not a rotation.
func (m Matrix3x3) Orientation(q vecTypes.Quaternion) matTypes.Matrix {
	return rotationFromQuaternion(q, "Matrix3x3.Orientation")
}

// quaternionXYZW returns q's components. A vec.Quaternion or a pointer to one is read directly; any other
// vecTypes.Quaternion of 4 components (a quaternion type of the caller's, a slice-backed vec.Vector) through its
// XYZW. Anything else panics, naming op and the type it was given.
func quaternionXYZW(q vecTypes.Quaternion, op string) (x, y, z, w float32) {
	switch v := q.(type) {
	case vec.Quaternion:
		return v[0], v[1], v[2], v[3]
	case *vec.Quaternion:
		return v[0], v[1], v[2], v[3]
	}
	if q == nil || q.Len() != 4 {
		panic(fmt.Sprintf("%s: expected a quaternion of 4 components, got %T", op, q))
	}
	return q.XYZW()
}

// rotationFromQuaternion is the rotation matrix of the quaternion q (x, y, z, w); op names the method that asks.
func rotationFromQuaternion(q vecTypes.Quaternion, op string) Matrix3x3 {
	x, y, z, w := quaternionXYZW(q, op)
	xx := x * x
	yy := y * y
	zz := z * z
	xy := x * y
	xz := x * z
	yz := y * z
	wx := w * x
	wy := w * y
	wz := w * z

	return Matrix3x3{
		{1 - 2*(yy+zz), 2 * (xy - wz), 2 * (xz + wy)},
		{2 * (xy + wz), 1 - 2*(xx+zz), 2 * (yz - wx)},
		{2 * (xz - wy), 2 * (yz + wx), 1 - 2*(xx+yy)},
	}
}

// CopyFrom does nothing: m is a value, so a method cannot change the caller's matrix. Use SetSubmatrix(0, 0, src),
// which returns the new value.
func (m Matrix3x3) CopyFrom(src matTypes.Matrix) {
	// noop
}

// Eye returns the 3x3 identity matrix; the receiver's elements are not used.
func (m Matrix3x3) Eye() matTypes.Matrix {
	return Matrix3x3{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}
}

// Row returns row i as a vec.Vector3D copy. It panics with an index error if row is outside [0, 3).
func (m Matrix3x3) Row(row int) vecTypes.Vector {
	if row < 0 || row >= 3 {
		panic(indexError{"Matrix3x3.Row", row})
	}
	return vec.Vector3D{m[row][0], m[row][1], m[row][2]}
}

// Col returns column col as a vec.Vector3D copy; the vector argument is ignored. It panics with an index error if col
// is outside [0, 3).
func (m Matrix3x3) Col(col int, _ vecTypes.Vector) vecTypes.Vector {
	if col < 0 || col >= 3 {
		panic(indexError{"Matrix3x3.Col", col})
	}
	return vec.Vector3D{m[0][col], m[1][col], m[2][col]}
}

// SetRow returns a copy of m with row row replaced by v; m is unchanged. v must be a vec.Vector3D value or a
// *vec.Vector3D: any other type panics at the type assertion. It panics if row is outside [0, 3).
func (m Matrix3x3) SetRow(row int, v vecTypes.Vector) matTypes.Matrix {
	if row < 0 || row >= 3 {
		panic(fmt.Sprintf("Matrix3x3.SetRow: index %d out of range", row))
	}
	var vecVal vec.Vector3D
	if p, ok := v.(*vec.Vector3D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector3D)
	}
	res := m
	res[row][0], res[row][1], res[row][2] = vecVal[0], vecVal[1], vecVal[2]
	return res
}

// SetCol returns a copy of m with column col replaced by v; m is unchanged. v must be a vec.Vector3D value or a
// *vec.Vector3D: any other type panics at the type assertion. It panics if col is outside [0, 3).
func (m Matrix3x3) SetCol(col int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 3 {
		panic(fmt.Sprintf("Matrix3x3.SetCol: index %d out of range", col))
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
// panics at the type assertion). It panics if col is outside [0, 3) or rowStart outside [0, 3).
func (m Matrix3x3) SetColFromRow(col int, rowStart int, v vecTypes.Vector) matTypes.Matrix {
	if col < 0 || col >= 3 {
		panic(fmt.Sprintf("Matrix3x3.SetColFromRow: column %d out of range", col))
	}
	if rowStart < 0 || rowStart > 2 {
		panic(fmt.Sprintf("Matrix3x3.SetColFromRow: rowStart %d out of range", rowStart))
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

// GetCol returns column col as a vec.Vector3D copy, like Col; the vector argument is ignored. It panics with an index
// error if col is outside [0, 3).
func (m Matrix3x3) GetCol(col int, _ vecTypes.Vector) vecTypes.Vector {
	if col < 0 || col >= 3 {
		panic(indexError{"Matrix3x3.GetCol", col})
	}
	return vec.Vector3D{m[0][col], m[1][col], m[2][col]}
}

// Diagonal returns the main diagonal as a vec.Vector3D copy; the vector argument is ignored.
func (m Matrix3x3) Diagonal(_ vecTypes.Vector) vecTypes.Vector {
	return vec.Vector3D{m[0][0], m[1][1], m[2][2]}
}

// SetDiagonal returns a copy of m with its main diagonal replaced by v; m is unchanged. v must be a vec.Vector3D value
// or a *vec.Vector3D (any other type panics at the type assertion).
func (m Matrix3x3) SetDiagonal(v vecTypes.Vector) matTypes.Matrix {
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

// Submatrix returns m itself when row and col are both 0 and panics for any other position: a fixed-size matrix has no
// smaller submatrix to give. The destination argument is ignored.
func (m Matrix3x3) Submatrix(row, col int, _ matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return m
	}
	panic("Matrix3x3.Submatrix: unsupported submatrix extraction")
}

// SetSubmatrix returns m1 as a Matrix3x3 when row and col are both 0, that is, it replaces the whole matrix; m1 may be
// a Matrix3x3 or a *Matrix3x3, anything else panics. It panics for any other placement.
func (m Matrix3x3) SetSubmatrix(row, col int, m1 matTypes.Matrix) matTypes.Matrix {
	if row == 0 && col == 0 {
		return asMatrix3x3(m1, "Matrix3x3.SetSubmatrix")
	}
	panic("Matrix3x3.SetSubmatrix: unsupported submatrix placement")
}

// SetSubmatrixRaw returns the Matrix3x3 of the first 9 values of m1 in row-major order, as New3x3 does, when row and
// col are 0, rows1 and cols1 are 3 and m1 has at least 9 values. It panics for any other block or placement.
func (m Matrix3x3) SetSubmatrixRaw(row, col, rows1, cols1 int, m1 ...float32) matTypes.Matrix {
	if rows1 == 3 && cols1 == 3 && row == 0 && col == 0 && len(m1) >= 9 {
		return New3x3(m1...)
	}
	panic("Matrix3x3.SetSubmatrixRaw: unsupported parameters")
}

// Clone returns m: as a value, it is its own copy.
func (m Matrix3x3) Clone() matTypes.Matrix { return m }

// Transpose returns the Matrix3x3 transpose of m1, a Matrix3x3 or a *Matrix3x3; any other type panics. The receiver's
// elements are not used.
func (m Matrix3x3) Transpose(m1 matTypes.Matrix) matTypes.Matrix {
	var src Matrix3x3
	switch v := m1.(type) {
	case Matrix3x3:
		src = v
	case *Matrix3x3:
		src = *v
	default:
		panic("mat: Matrix3x3.Transpose: operand must be Matrix3x3 or *Matrix3x3")
	}
	var res Matrix3x3
	for j := 0; j < 3; j++ {
		res[j][0] = src[0][j]
		res[j][1] = src[1][j]
		res[j][2] = src[2][j]
	}
	return res
}

// Add returns the element-wise sum m + m1 as a new value; m1 must be a Matrix3x3 or a *Matrix3x3, anything else
// panics. Neither operand is changed.
func (m Matrix3x3) Add(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix3x3
	switch v := m1.(type) {
	case Matrix3x3:
		other = v
	case *Matrix3x3:
		other = *v
	default:
		panic("mat: Matrix3x3.Add: operand must be Matrix3x3 or *Matrix3x3")
	}
	res := m
	for j := 0; j < 3; j++ {
		res[0][j] += other[0][j]
		res[1][j] += other[1][j]
		res[2][j] += other[2][j]
	}
	return res
}

// Sub returns the element-wise difference m - m1 as a new value; m1 must be a Matrix3x3 or a *Matrix3x3, anything else
// panics. Neither operand is changed.
func (m Matrix3x3) Sub(m1 matTypes.Matrix) matTypes.Matrix {
	var other Matrix3x3
	switch v := m1.(type) {
	case Matrix3x3:
		other = v
	case *Matrix3x3:
		other = *v
	default:
		panic("mat: Matrix3x3.Sub: operand must be Matrix3x3 or *Matrix3x3")
	}
	res := m
	for j := 0; j < 3; j++ {
		res[0][j] -= other[0][j]
		res[1][j] -= other[1][j]
		res[2][j] -= other[2][j]
	}
	return res
}

// MulC returns m with every element multiplied by c; m is unchanged.
func (m Matrix3x3) MulC(c float32) matTypes.Matrix {
	return Matrix3x3{
		{m[0][0] * c, m[0][1] * c, m[0][2] * c},
		{m[1][0] * c, m[1][1] * c, m[1][2] * c},
		{m[2][0] * c, m[2][1] * c, m[2][2] * c},
	}
}

// DivC returns m with every element multiplied by 1/c, the reciprocal being computed once; m is unchanged. It panics
// if c is 0.
func (m Matrix3x3) DivC(c float32) matTypes.Matrix {
	if c == 0 {
		panic("Matrix3x3.DivC: divide by zero")
	}
	inv := 1 / c
	res := m
	for i := 0; i < 3; i++ {
		res[i][0] *= inv
		res[i][1] *= inv
		res[i][2] *= inv
	}
	return res
}

// Mul returns the product a*b, a Matrix3x3 and a Matrix3x3 (value or pointer, anything else panics). The receiver's
// elements are not used.
func (m Matrix3x3) Mul(a matTypes.Matrix, b matTypes.Matrix) matTypes.Matrix {
	var res Matrix3x3
	mul3x3(&res, a, b)
	return res
}

// mul3x3 writes Matrix3x3.Mul to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mul3x3(dst *Matrix3x3, a, b matTypes.Matrix) {
	left, ok := a.(Matrix3x3)
	if !ok {
		left = asMatrix3x3(a, "Matrix3x3.Mul.left")
	}
	right, ok := b.(Matrix3x3)
	if !ok {
		right = asMatrix3x3(b, "Matrix3x3.Mul.right")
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
}

// MulDiag returns a with its column j multiplied by b[j], that is a*diag(b); a is a Matrix3x3 (value or pointer) and b
// a vec.Vector3D value or a *vec.Vector3D, anything else panics. The receiver's elements are not used.
func (m Matrix3x3) MulDiag(a matTypes.Matrix, b vecTypes.Vector) matTypes.Matrix {
	var res Matrix3x3
	mulDiag3x3(&res, a, b)
	return res
}

// mulDiag3x3 writes Matrix3x3.MulDiag to dst. It is kept apart from the method so that the method is small enough to be
// inlined into its caller: the caller then boxes the result itself, on its stack when the result does not outlive it,
// and the kernel computes into the caller's result, so that the product is not copied on the way.
//
//go:noinline
func mulDiag3x3(dst *Matrix3x3, a matTypes.Matrix, b vecTypes.Vector) {
	src, ok := a.(Matrix3x3)
	if !ok {
		src = asMatrix3x3(a, "Matrix3x3.MulDiag")
	}
	var diag vec.Vector3D
	if p, ok := b.(*vec.Vector3D); ok {
		diag = *p
	} else {
		diag = b.(vec.Vector3D)
	}
	*dst = Matrix3x3{
		{src[0][0] * diag[0], src[0][1] * diag[1], src[0][2] * diag[2]},
		{src[1][0] * diag[0], src[1][1] * diag[1], src[1][2] * diag[2]},
		{src[2][0] * diag[0], src[2][1] * diag[1], src[2][2] * diag[2]},
	}
}

// MulVec returns m*v as a vec.Vector3D; v must be a vec.Vector3D value or a *vec.Vector3D, anything else panics. The
// destination argument is ignored.
func (m Matrix3x3) MulVec(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	var vecVal vec.Vector3D
	if p, ok := v.(*vec.Vector3D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector3D)
	}
	var res vec.Vector3D
	for i := 0; i < 3; i++ {
		res[i] = m[i][0]*vecVal[0] + m[i][1]*vecVal[1] + m[i][2]*vecVal[2]
	}
	return res
}

// MulVecT returns the transpose of m times v, mᵀ*v, as a vec.Vector3D; v must be a vec.Vector3D value or a
// *vec.Vector3D, anything else panics. The destination argument is ignored.
func (m Matrix3x3) MulVecT(v vecTypes.Vector, _ vecTypes.Vector) vecTypes.Vector {
	var vecVal vec.Vector3D
	if p, ok := v.(*vec.Vector3D); ok {
		vecVal = *p
	} else {
		vecVal = v.(vec.Vector3D)
	}
	var res vec.Vector3D
	for j := 0; j < 3; j++ {
		res[j] = m[0][j]*vecVal[0] + m[1][j]*vecVal[1] + m[2][j]*vecVal[2]
	}
	return res
}

// Det returns the determinant by cofactor expansion along the first row.
func (m Matrix3x3) Det() float32 {
	return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) -
		m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) +
		m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
}

// LU always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) LU(_, _ matTypes.Matrix) {
	panic("Matrix3x3.LU: not supported in fixed matrix implementation")
}

// Cholesky always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) Cholesky(matTypes.Matrix) error {
	panic("Matrix3x3.Cholesky: not supported in fixed matrix implementation")
}

// CholeskySolve always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) CholeskySolve(vecTypes.Vector, vecTypes.Vector) error {
	panic("Matrix3x3.CholeskySolve: not supported in fixed matrix implementation")
}

// QRDecompose always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) QRDecompose(*matTypes.QRResult) error {
	panic("Matrix3x3.QRDecompose: not supported in fixed matrix implementation")
}

// QR always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) QR(*matTypes.QRResult) error {
	panic("Matrix3x3.QR: not supported in fixed matrix implementation")
}

// PseudoInverse always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) PseudoInverse(matTypes.Matrix) error {
	panic("Matrix3x3.PseudoInverse: not supported in fixed matrix implementation")
}

// DampedLeastSquares always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) DampedLeastSquares(float32, matTypes.Matrix) error {
	panic("Matrix3x3.DampedLeastSquares: not supported in fixed matrix implementation")
}

// SVD always panics: the fixed-size Matrix3x3 does not implement it; use the slice-backed Matrix.
func (m Matrix3x3) SVD(*matTypes.SVDResult) error {
	panic("Matrix3x3.SVD: not supported in fixed matrix implementation")
}

// Quaternion returns the unit quaternion (x, y, z, w) of the rotation matrix m: it
// inverts Orientation, so Orientation(m.Quaternion()) is m. The input is taken
// to be a rotation matrix; it is not checked or orthonormalised, and a matrix
// that is not one gives a quaternion that is not a unit.
//
// The slice Matrix.Quaternion reads the matrix the other way round and returns
// the conjugate of this result.
func (m Matrix3x3) Quaternion() vecTypes.Quaternion {
	var q vec.Quaternion
	switch trace := m[0][0] + m[1][1] + m[2][2]; {
	case trace > 0:
		s := 2 * math32.Sqrt(1+trace)
		q = vec.Quaternion{(m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, s / 4}
	case m[0][0] > m[1][1] && m[0][0] > m[2][2]:
		s := 2 * math32.Sqrt(1+m[0][0]-m[1][1]-m[2][2])
		q = vec.Quaternion{s / 4, (m[0][1] + m[1][0]) / s, (m[0][2] + m[2][0]) / s, (m[2][1] - m[1][2]) / s}
	case m[1][1] > m[2][2]:
		s := 2 * math32.Sqrt(1+m[1][1]-m[0][0]-m[2][2])
		q = vec.Quaternion{(m[0][1] + m[1][0]) / s, s / 4, (m[1][2] + m[2][1]) / s, (m[0][2] - m[2][0]) / s}
	default:
		s := 2 * math32.Sqrt(1+m[2][2]-m[0][0]-m[1][1])
		q = vec.Quaternion{(m[0][2] + m[2][0]) / s, (m[1][2] + m[2][1]) / s, s / 4, (m[1][0] - m[0][1]) / s}
	}
	return &q
}

// FromDiagonal3x3 returns the 3x3 matrix with d0, d1, d2 on the diagonal and zeros elsewhere.
func FromDiagonal3x3(d0, d1, d2 float32) Matrix3x3 {
	return Matrix3x3{{d0, 0, 0}, {0, d1, 0}, {0, 0, d2}}
}
