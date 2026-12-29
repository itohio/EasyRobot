package mat

import (
	"errors"
	"fmt"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
)

const (
	// SingularityTolerance is the threshold under which Inverse reports ErrSingular. It is absolute: it is not scaled by
	// the entries of the matrix. What is compared with it depends on the
	// type. Matrix2x2 and Matrix3x3 compare |det| (so a scaled identity s*I fails below s = 1e-3 for 2x2 and 1e-2 for
	// 3x3, since det = s^n); Matrix4x4 and Matrix (LU by fp32.Getrf_IP) compare each pivot, the largest element of its
	// column left in the elimination, strictly under the threshold (s*I fails below s = 1e-6).
	//
	// So at a small scale a well conditioned matrix is rejected (a sensor covariance in units where it is 1e-7 cannot be
	// inverted), and at a large scale a nearly singular one is accepted, its inverse then limited by float32 rounding: the
	// pivot left by [[1,1],[1,1+e]] with e one float32 step is 1.2e-7 and fails, the same matrix times 1000 leaves 6.1e-5
	// and passes. Scale a matrix to entries near 1 before inverting it, and scale the inverse back, when either matters.
	// Matrix.Rank uses the same 1e-6 for its pivots; the pseudo-inverse is another rule.
	SingularityTolerance = 1e-6
)

var (
	// ErrNotSquare is returned when a square matrix is required (Inverse, Cholesky) and the matrix is not
	ErrNotSquare = errors.New("matrix must be square for inverse")
	// ErrSingular is returned when trying to invert a singular matrix, or to solve with one (CholeskySolve)
	ErrSingular = errors.New("matrix is singular (determinant near zero)")
	// ErrEmptyMatrix is returned by Cholesky, CholeskySolve, QRDecompose and SVD for a matrix with no elements
	ErrEmptyMatrix = errors.New("matrix is empty")
	// ErrSizeMismatch is returned by Cholesky and CholeskySolve when the destination or the vector does not fit the matrix
	ErrSizeMismatch = errors.New("operand size does not match the matrix")
	// ErrNotPositiveDefinite is returned by Cholesky and CholeskySolve for a matrix that is not positive definite
	ErrNotPositiveDefinite = errors.New("matrix is not positive definite")
	// ErrTooFewRows is returned by QRDecompose and SVD for a matrix with fewer rows than columns
	ErrTooFewRows = errors.New("matrix has fewer rows than columns")
	// ErrNotDecomposed is returned by QR when QRDecompose has not filled the result yet
	ErrNotDecomposed = errors.New("matrix is not decomposed")
	// ErrDecompositionFailed is returned when the factorization routine behind QRDecompose, QR or SVD reports failure
	ErrDecompositionFailed = errors.New("matrix decomposition failed")
	// ErrUnsupportedDst is returned by Inverse for a destination it cannot write the result into: nil, a value of a
	// fixed-size type (a copy), a nil pointer, or a type of another package
	ErrUnsupportedDst = errors.New("destination matrix type is not supported")
)

// kindError is an error that reads as msg and matches kind with errors.Is, so a failure can keep the text it has
// always had and still be told apart from the others.
type kindError struct {
	msg  string
	kind error
}

func (e *kindError) Error() string { return e.msg }
func (e *kindError) Unwrap() error { return e.kind }

// errKind returns an error that prints msg and matches kind.
func errKind(kind error, msg string) error { return &kindError{msg: msg, kind: kind} }

// Inverse calculates the inverse of a square matrix using LU decomposition.
// Returns an error if the matrix is not square or singular: a pivot of the elimination with an absolute value under
// SingularityTolerance (1e-6) is singular, whatever the scale of the matrix (see SingularityTolerance).
// dst receives the result: a Matrix of the same size, or a pointer to a Matrix2x2, Matrix3x3 or Matrix4x4 of the
// same size. A dst of another size is ErrSizeMismatch, one of another kind ErrUnsupportedDst.
func (m Matrix) Inverse(dst matTypes.Matrix) error {
	rows := len(m)
	if rows == 0 {
		return ErrNotSquare
	}
	cols := len(m[0])
	if rows != cols {
		return ErrNotSquare
	}

	if out, ok := dst.(Matrix); ok {
		if len(out) != rows || len(out[0]) != cols {
			return sizeMismatch(dst, rows)
		}
		return m.invertInto(out.Flat(), len(out[0]))
	}
	if rows > maxFixedSize {
		return putSquare(dst, rows, nil) // no fixed-size type holds it: an error, whatever dst is
	}

	var inv [maxFixedSize * maxFixedSize]float32
	if err := m.invertInto(inv[:rows*rows], rows); err != nil {
		return err
	}
	return putSquare(dst, rows, func(i, j int) float32 { return inv[i*rows+j] })
}

// invertInto writes the inverse of the square matrix m, by LU decomposition, into inv (row-major, ldInv per row).
func (m Matrix) invertInto(inv []float32, ldInv int) error {
	rows := len(m)
	mFlat := m.Flat()
	ldA := len(m[0])

	work := make([]float32, len(mFlat))
	copy(work, mFlat)
	ipiv := make([]int, rows)
	if err := fp32.Getrf_IP(work, ipiv, ldA, rows, rows); err != nil {
		return ErrSingular
	}

	// Use Getri to compute inverse from LU decomposition
	if err := fp32.Getri(inv, work, ldA, ldInv, rows, ipiv); err != nil {
		return ErrSingular
	}

	return nil
}

// maxFixedSize is the order of the largest fixed-size square matrix type, Matrix4x4.
const maxFixedSize = 4

// putSquare writes the n x n matrix at(i, j) into dst, which is a Matrix or a pointer to a Matrix2x2,
// Matrix3x3 or Matrix4x4 of that size: nothing is written to a dst that does not fit. A dst of another size, the
// rectangular types included, is ErrSizeMismatch; any other dst is ErrUnsupportedDst.
func putSquare(dst matTypes.Matrix, n int, at func(i, j int) float32) error {
	switch out := dst.(type) {
	case Matrix:
		if len(out) != n {
			return sizeMismatch(dst, n)
		}
		for i := range out {
			if len(out[i]) != n {
				return sizeMismatch(dst, n)
			}
		}
		for i := range out {
			putRow(out[i], i, at)
		}
	case *Matrix2x2:
		if out == nil {
			return unsupportedDst(dst)
		}
		if n != 2 {
			return sizeMismatch(dst, n)
		}
		for i := range out {
			putRow(out[i][:], i, at)
		}
	case *Matrix3x3:
		if out == nil {
			return unsupportedDst(dst)
		}
		if n != 3 {
			return sizeMismatch(dst, n)
		}
		for i := range out {
			putRow(out[i][:], i, at)
		}
	case *Matrix4x4:
		if out == nil {
			return unsupportedDst(dst)
		}
		if n != 4 {
			return sizeMismatch(dst, n)
		}
		for i := range out {
			putRow(out[i][:], i, at)
		}
	case *Matrix3x4:
		if out == nil {
			return unsupportedDst(dst)
		}
		return sizeMismatch(dst, n)
	case *Matrix4x3:
		if out == nil {
			return unsupportedDst(dst)
		}
		return sizeMismatch(dst, n)
	default:
		return unsupportedDst(dst)
	}
	return nil
}

func putRow(row []float32, i int, at func(i, j int) float32) {
	for j := range row {
		row[j] = at(i, j)
	}
}

func sizeMismatch(dst matTypes.Matrix, n int) error {
	return errKind(ErrSizeMismatch, fmt.Sprintf("inverse: destination %s does not hold a %dx%d matrix", typeName(dst), n, n))
}

func unsupportedDst(dst matTypes.Matrix) error {
	return errKind(ErrUnsupportedDst, fmt.Sprintf("inverse: unsupported destination type %s", typeName(dst)))
}

// Inverse calculates the inverse of a Matrix2x2 using direct formula. A determinant with an absolute value under
// SingularityTolerance (1e-6) is singular, whatever the scale of the matrix: s*I is rejected below s = 1e-3.
func (m Matrix2x2) Inverse(dst matTypes.Matrix) error {
	det := m.Det()
	if math32.Abs(det) < SingularityTolerance {
		return ErrSingular
	}

	inv := Matrix2x2{
		{m[1][1] / det, -m[0][1] / det},
		{-m[1][0] / det, m[0][0] / det},
	}

	if out, ok := dst.(*Matrix2x2); ok && out != nil {
		*out = inv
		return nil
	}
	return putMatrix2x2(dst, inv)
}

// putMatrix2x2 stores inv into a dst that is not a *Matrix2x2, apart from the hot path in Inverse so the
// closure it needs does not weigh on that.
func putMatrix2x2(dst matTypes.Matrix, inv Matrix2x2) error {
	return putSquare(dst, 2, func(i, j int) float32 { return inv[i][j] })
}

// Inverse calculates the inverse of a Matrix3x3 using direct formula. A determinant with an absolute value under
// SingularityTolerance (1e-6) is singular, whatever the scale of the matrix: s*I is rejected below s = 1e-2.
func (m Matrix3x3) Inverse(dst matTypes.Matrix) error {
	det := m.Det()
	if math32.Abs(det) < SingularityTolerance {
		return ErrSingular
	}

	invDet := 1.0 / det

	inv := Matrix3x3{
		{(m[1][1]*m[2][2] - m[1][2]*m[2][1]) * invDet, (m[0][2]*m[2][1] - m[0][1]*m[2][2]) * invDet, (m[0][1]*m[1][2] - m[0][2]*m[1][1]) * invDet},
		{(m[1][2]*m[2][0] - m[1][0]*m[2][2]) * invDet, (m[0][0]*m[2][2] - m[0][2]*m[2][0]) * invDet, (m[0][2]*m[1][0] - m[0][0]*m[1][2]) * invDet},
		{(m[1][0]*m[2][1] - m[1][1]*m[2][0]) * invDet, (m[0][1]*m[2][0] - m[0][0]*m[2][1]) * invDet, (m[0][0]*m[1][1] - m[0][1]*m[1][0]) * invDet},
	}

	if out, ok := dst.(*Matrix3x3); ok && out != nil {
		*out = inv
		return nil
	}
	return putMatrix3x3(dst, inv)
}

// putMatrix3x3 stores inv into a dst that is not a *Matrix3x3, apart from the hot path in Inverse so the
// closure it needs does not weigh on that.
func putMatrix3x3(dst matTypes.Matrix, inv Matrix3x3) error {
	return putSquare(dst, 3, func(i, j int) float32 { return inv[i][j] })
}

// Inverse calculates the inverse of a Matrix4x4 by Gauss-Jordan elimination
// with partial (row) pivoting, so matrices with a zero leading element such
// as 90° poses invert correctly. A pivot with an absolute value under SingularityTolerance (1e-6) is singular, whatever
// the scale of the matrix: s*I is rejected below s = 1e-6.
func (m Matrix4x4) Inverse(dst matTypes.Matrix) error {
	a := m
	inv := Matrix4x4{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}
	for col := 0; col < 4; col++ {
		pivot := col
		maxVal := math32.Abs(a[col][col])
		for r := col + 1; r < 4; r++ {
			if v := math32.Abs(a[r][col]); v > maxVal {
				maxVal = v
				pivot = r
			}
		}
		if maxVal < SingularityTolerance {
			return ErrSingular
		}
		if pivot != col {
			a[col], a[pivot] = a[pivot], a[col]
			inv[col], inv[pivot] = inv[pivot], inv[col]
		}
		invPivot := 1 / a[col][col]
		for c := range 4 {
			a[col][c] *= invPivot
			inv[col][c] *= invPivot
		}
		for r := range 4 {
			if r == col {
				continue
			}
			f := a[r][col]
			if f == 0 {
				continue
			}
			for c := range 4 {
				a[r][c] -= f * a[col][c]
				inv[r][c] -= f * inv[col][c]
			}
		}
	}
	if out, ok := dst.(*Matrix4x4); ok && out != nil {
		*out = inv
		return nil
	}
	return putMatrix4x4(dst, inv)
}

// putMatrix4x4 stores inv into a dst that is not a *Matrix4x4, apart from the hot path in Inverse so the
// closure it needs does not weigh on that.
func putMatrix4x4(dst matTypes.Matrix, inv Matrix4x4) error {
	return putSquare(dst, 4, func(i, j int) float32 { return inv[i][j] })
}
