package mat

import (
	"errors"
	"fmt"

	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
)

const (
	// SingularityTolerance is the tolerance for detecting singular matrices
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
// Returns error if matrix is not square or singular.
// Destination matrix must be properly sized (same as source).
func (m Matrix) Inverse(dst matTypes.Matrix) error {
	rows := len(m)
	if rows == 0 {
		return ErrNotSquare
	}
	cols := len(m[0])
	if rows != cols {
		return ErrNotSquare
	}

	var dstMat Matrix
	switch out := dst.(type) {
	case *Matrix2x2:
		dstMat = out.View().(Matrix)
	case *Matrix3x3:
		dstMat = out.View().(Matrix)
	case *Matrix4x4:
		dstMat = out.View().(Matrix)
	case *Matrix4x3:
		dstMat = out.View().(Matrix)
	case *Matrix3x4:
		dstMat = out.View().(Matrix)
	case Matrix:
		dstMat = out
	default:
		panic(fmt.Sprintf("Matrix2x2.Inverse: unsupported destination type %T", dst))
	}

	mFlat := m.Flat()
	dstFlat := dstMat.Flat()
	ldA := len(m[0])
	ldInv := len(dstMat[0])

	work := make([]float32, len(mFlat))
	copy(work, mFlat)
	ipiv := make([]int, rows)
	if err := fp32.Getrf_IP(work, ipiv, ldA, rows, cols); err != nil {
		return ErrSingular
	}

	// Use Getri to compute inverse from LU decomposition
	if err := fp32.Getri(dstFlat, work, ldA, ldInv, rows, ipiv); err != nil {
		return ErrSingular
	}

	return nil
}

// Inverse calculates the inverse of a Matrix2x2 using direct formula.
func (m Matrix2x2) Inverse(dst matTypes.Matrix) error {
	det := m.Det()
	if math32.Abs(det) < SingularityTolerance {
		return ErrSingular
	}

	inv := Matrix2x2{
		{m[1][1] / det, -m[0][1] / det},
		{-m[1][0] / det, m[0][0] / det},
	}

	switch out := dst.(type) {
	case *Matrix2x2:
		*out = inv
	case Matrix2x2:
		panic("Matrix2x2.Inverse: destination must be *Matrix2x2")
	default:
		panic(fmt.Sprintf("Matrix2x2.Inverse: unsupported destination type %T", dst))
	}

	return nil
}

// Inverse calculates the inverse of a Matrix3x3 using direct formula.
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

	switch out := dst.(type) {
	case *Matrix3x3:
		*out = inv
	case Matrix:
		out.CopyFrom(inv.View())
	case Matrix3x3:
		panic("Matrix3x3.Inverse: destination must be *Matrix3x3")
	default:
		panic(fmt.Sprintf("Matrix3x3.Inverse: unsupported destination type %T", dst))
	}

	return nil
}

// Inverse calculates the inverse of a Matrix4x4 by Gauss-Jordan elimination
// with partial (row) pivoting, so matrices with a zero leading element such
// as 90° poses invert correctly.
func (m Matrix4x4) Inverse(dst matTypes.Matrix) error {
	out := dst.(*Matrix4x4)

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
	*out = inv
	return nil
}
