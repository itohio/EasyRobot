// Package mat provides Cholesky decomposition implementation.
// Decomposes positive definite matrix into L * L^T where L is lower triangular.
// Note: NOT in reference code, but useful for positive definite systems.

package mat

import (
	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Cholesky computes Cholesky decomposition.
// M = L * L^T (for positive definite M)
// Returns error if matrix is not positive definite.
// dst must be square matrix of same size as m.
func (m Matrix) Cholesky(dst matTypes.Matrix) error {
	if len(m) == 0 || len(m[0]) == 0 {
		return errKind(ErrEmptyMatrix, "cholesky: empty matrix")
	}

	rows := len(m)
	cols := len(m[0])

	if rows != cols {
		return errKind(ErrNotSquare, "cholesky: matrix must be square")
	}

	dstMat := dst.View().(Matrix)

	if len(dstMat) != rows || len(dstMat[0]) != cols {
		return errKind(ErrSizeMismatch, "cholesky: destination matrix size mismatch")
	}

	for i := range dstMat {
		for j := range dstMat[i] {
			dstMat[i][j] = 0
		}
	}

	n := rows
	var sum, d float32

	for i := 0; i < n; i++ {
		for j := 0; j <= i; j++ {
			sum = m[i][j]
			if j > 0 {
				dstRowI := dstMat[i][:j]
				dstRowJ := dstMat[j][:j]
				sum -= fp32.Dot(dstRowI, dstRowJ, 1, 1, j)
			}
			if i == j {
				if sum <= 0 {
					return errKind(ErrNotPositiveDefinite, "cholesky: matrix is not positive definite")
				}
				d = math32.Sqrt(sum)
				dstMat[i][j] = d
			} else {
				if dstMat[j][j] == 0 {
					return errKind(ErrNotPositiveDefinite, "cholesky: matrix is not positive definite")
				}
				dstMat[i][j] = sum / dstMat[j][j]
			}
		}
	}

	return nil
}

// CholeskySolve solves A * x = b using Cholesky decomposition.
// A must be positive definite.
// Computes L from A using Cholesky, then solves L * y = b, then L^T * x = y.
func (m Matrix) CholeskySolve(b vecTypes.Vector, dst vecTypes.Vector) error {
	if len(m) == 0 || len(m[0]) == 0 {
		return errKind(ErrEmptyMatrix, "cholesky solve: empty matrix")
	}

	n := len(m)
	srcVec := b.View().(vec.Vector)
	dstVec := dst.View().(vec.Vector)
	if len(srcVec) != n || len(dstVec) != n {
		return errKind(ErrSizeMismatch, "cholesky solve: vector size mismatch")
	}

	// Compute Cholesky decomposition
	L := New(n, n)
	if err := m.Cholesky(L); err != nil {
		return err
	}

	// Solve L * y = b (forward substitution)
	// Note: Trmv computes y = L*x (multiplication), not L^(-1)*x (solving)
	// So we use manual forward substitution optimized with Dot
	y := make(vec.Vector, n)
	copy(y, srcVec)
	for i := 0; i < n; i++ {
		sum := y[i]
		if i > 0 {
			LRow := L[i][:i]
			yVec := y[:i]
			sum -= fp32.Dot(LRow, yVec, 1, 1, i)
		}
		if L[i][i] == 0 {
			return errKind(ErrSingular, "cholesky solve: singular matrix")
		}
		y[i] = sum / L[i][i]
	}

	// Solve L^T * x = y (backward substitution)
	// Note: Trmv computes y = op(A)*x (multiplication), not op(A)^(-1)*x (solving)
	// So we use manual backward substitution optimized with Dot
	for i := n - 1; i >= 0; i-- {
		sum := y[i]
		// Use Dot for inner product (accessing L columns)
		if i < n-1 {
			// Extract column i of L (rows i+1 to n-1) using flattened matrix
			LFlat := L.Flat()
			cols := len(L[0])
			LColStart := (i+1)*cols + i
			dstTail := dstVec[i+1:]
			sum -= fp32.Dot(LFlat[LColStart:], dstTail, cols, 1, n-i-1)
		}
		if L[i][i] == 0 {
			return errKind(ErrSingular, "cholesky solve: singular matrix")
		}
		dstVec[i] = sum / L[i][i]
	}

	return nil
}
