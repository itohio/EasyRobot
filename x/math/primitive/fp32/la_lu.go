// LU factorisation, in place and out of place, and inversion from it.

package fp32

import (
	"github.com/chewxy/math32"
)

// Getrf_IP is GETRF_IP: it computes the LU decomposition with partial pivoting (in-place).
// On input: a contains M × N matrix
// On output: a contains L (below diagonal) and U (on/above diagonal)
//
//	ipiv contains pivot indices (length min(M,N))
//
// A pivot, the largest element on or below the diagonal in its column, with absolute value under 1e-6 returns
// ErrSingularMatrix. The threshold is absolute, not relative to the size of the entries: see mat.SingularityTolerance.
func Getrf_IP(a []float32, ipiv []int, ldA, M, N int) error {
	if M <= 0 || N <= 0 {
		return ErrBadDimensions
	}
	if len(a) < M*ldA {
		return ErrBadDimensions
	}
	if len(ipiv) < imin(M, N) {
		return ErrBadDimensions
	}

	minMN := imin(M, N)
	var i, j, k, p int
	var maxVal, val float32

	// Initialize pivot array
	for i = 0; i < minMN; i++ {
		ipiv[i] = i
	}

	// LU decomposition with partial pivoting
	for k = 0; k < minMN; k++ {
		// Find pivot
		p = k
		maxVal = math32.Abs(getElem(a, ldA, k, k))
		for i = k + 1; i < M; i++ {
			val = math32.Abs(getElem(a, ldA, i, k))
			if val > maxVal {
				maxVal = val
				p = i
			}
		}
		ipiv[k] = p

		// Swap rows if needed
		if p != k {
			swapRows(a, ldA, k, p, N)
		}

		// Check for singularity
		akk := getElem(a, ldA, k, k)
		if math32.Abs(akk) < 1e-6 {
			return ErrSingularMatrix
		}

		// Compute multipliers and update matrix
		for i = k + 1; i < M; i++ {
			aik := getElem(a, ldA, i, k) / akk
			setElem(a, ldA, i, k, aik) // Store L factor

			// Update submatrix
			for j = k + 1; j < N; j++ {
				val = getElem(a, ldA, i, j) - aik*getElem(a, ldA, k, j)
				setElem(a, ldA, i, j, val)
			}
		}
	}

	return nil
}

// Getrf is GETRF: it computes the LU decomposition with partial pivoting.
// A = P * L * U
// On input: a contains M × N matrix (row-major, ldA ≥ N)
// On output: l contains M × min(M,N) lower triangular matrix (unit diagonal)
//
//	u contains min(M,N) × N upper triangular matrix
//	ipiv contains pivot indices (length min(M,N))
func Getrf(a, l, u []float32, ipiv []int, ldA, ldL, ldU, M, N int) error {
	if M <= 0 || N <= 0 {
		return ErrBadDimensions
	}
	if len(a) < M*ldA {
		return ErrBadDimensions
	}
	if len(l) < M*ldL || len(u) < imin(M, N)*ldU {
		return ErrBadDimensions
	}
	if len(ipiv) < imin(M, N) {
		return ErrBadDimensions
	}

	minMN := imin(M, N)
	var i, j int

	// Copy a to work space (we'll modify it)
	work := Pool.Get(M * ldA)
	defer Pool.Put(work)
	copy(work, a)

	// Perform LU with pivoting on work
	if err := Getrf_IP(work, ipiv, ldA, M, N); err != nil {
		return err
	}

	// Extract L and U from work
	for i = 0; i < M; i++ {
		for j = 0; j < minMN; j++ {
			if i > j {
				// Lower triangular (L)
				setElem(l, ldL, i, j, getElem(work, ldA, i, j))
			} else if i == j {
				// Diagonal - L has ones, U has values
				setElem(l, ldL, i, j, 1.0)
				setElem(u, ldU, i, j, getElem(work, ldA, i, j))
			}
		}
	}

	// Extract U upper triangular part
	for i = 0; i < minMN; i++ {
		for j = i; j < N; j++ {
			setElem(u, ldU, i, j, getElem(work, ldA, i, j))
		}
	}

	return nil
}

// Getri is GETRI: it computes the inverse using the LU decomposition.
// With P*A = L*U (ipiv holds P as the row exchanges Getrf_IP made, in order): A^(-1) = U^(-1) * L^(-1) * P
// Input: a contains LU decomposition from GETRF_IP, ipiv contains pivots
// Output: aInv contains the inverse
//
// A diagonal element of U with absolute value under 1e-6 returns ErrSingularMatrix, the threshold of Getrf_IP: absolute,
// not relative to the size of the entries.
func Getri(aInv, a []float32, ldA, ldInv, N int, ipiv []int) error {
	if N <= 0 {
		return ErrBadDimensions
	}
	if N != ldA || N != ldInv {
		return ErrNotSquare
	}
	if len(a) < N*ldA || len(aInv) < N*ldInv {
		return ErrBadDimensions
	}
	if len(ipiv) < N {
		return ErrBadDimensions
	}

	var i, j, k int
	var sum float32

	// Initialize inverse with identity matrix
	for i = 0; i < N; i++ {
		for j = 0; j < N; j++ {
			if i == j {
				setElem(aInv, ldInv, i, j, 1.0)
			} else {
				setElem(aInv, ldInv, i, j, 0.0)
			}
		}
	}

	// Apply the row exchanges from pivoting to the identity, in the order Getrf_IP made them: P*I with P*A = L*U
	for i = 0; i < N; i++ {
		if ipiv[i] != i {
			swapRows(aInv, ldInv, i, ipiv[i], N)
		}
	}

	// Solve L * Y = I for Y (forward substitution)
	// L is stored below diagonal in a
	for j = 0; j < N; j++ {
		for i = 0; i < N; i++ {
			sum = getElem(aInv, ldInv, i, j)
			for k = 0; k < i; k++ {
				sum -= getElem(a, ldA, i, k) * getElem(aInv, ldInv, k, j)
			}
			// L has unit diagonal
			setElem(aInv, ldInv, i, j, sum)
		}
	}

	// Solve U * X = Y for X (back substitution)
	// U is stored on/above diagonal in a
	for j = 0; j < N; j++ {
		for i = N - 1; i >= 0; i-- {
			sum = getElem(aInv, ldInv, i, j)
			for k = i + 1; k < N; k++ {
				sum -= getElem(a, ldA, i, k) * getElem(aInv, ldInv, k, j)
			}
			uii := getElem(a, ldA, i, i)
			if math32.Abs(uii) < 1e-6 {
				return ErrSingularMatrix
			}
			setElem(aInv, ldInv, i, j, sum/uii)
		}
	}

	return nil
}
