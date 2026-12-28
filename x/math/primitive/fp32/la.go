package fp32

import (
	"errors"

	"github.com/chewxy/math32"
)

// Default range value for numerical stability in Householder transforms
const DefaultRange = float32(1e30)

var (
	// ErrSingularMatrix is returned when trying to invert a singular matrix
	ErrSingularMatrix = errors.New("matrix is singular")
	// ErrNotSquare is returned when trying to invert a non-square matrix
	ErrNotSquare = errors.New("matrix must be square for inverse")
	// ErrBadDimensions is returned when dimensions are invalid
	ErrBadDimensions = errors.New("bad matrix dimensions")
	// ErrMaxIterations is returned when maximum iterations exceeded
	ErrMaxIterations = errors.New("maximum iterations exceeded")
)

// Helper functions for numerical computations

// sign returns the sign of b times the absolute value of a.
// Used in Householder transformations and other matrix algorithms.
func sign(a, b float32) float32 {
	if b >= 0.0 {
		return math32.Abs(a)
	}
	return -math32.Abs(a)
}

// fmax returns the maximum of two float32 values.
func fmax(a, b float32) float32 {
	if a > b {
		return a
	}
	return b
}

// fmin returns the minimum of two float32 values.
func fmin(a, b float32) float32 {
	if a < b {
		return a
	}
	return b
}

// imin returns the minimum of two int values.
func imin(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// pytag computes sqrt(a²+b²) without overflow.
// Used in SVD and other numerical algorithms to avoid numerical overflow.
func pytag(a, b float32) float32 {
	absa := math32.Abs(a)
	absb := math32.Abs(b)
	if absa > absb {
		return absa * math32.Sqrt(1.0+(absb/absa)*(absb/absa))
	}
	if absb == 0.0 {
		return 0.0
	}
	return absb * math32.Sqrt(1.0+(absa/absb)*(absa/absb))
}

// G1 computes Givens rotation matrix.
// Computes [cs  sn] such that [cs  sn] [a] -> [sig]
//
//	[-sn cs]           [-sn cs] [b]    [0 ]
//
// Returns cosine (cs), sine (sn), and sigma (sig = sqrt(a²+b²))
func G1(a, b float32) (cs, sn, sig float32) {
	var xr, yr float32

	if math32.Abs(a) > math32.Abs(b) {
		xr = b / a
		yr = math32.Sqrt(1 + xr*xr)
		cs = sign(1/yr, a)
		sn = cs * xr
		sig = math32.Abs(a) * yr
	} else {
		if b == 0 {
			sig = 0
			cs = 0
			sn = 1
		} else {
			xr = a / b
			yr = math32.Sqrt(1 + xr*xr)
			sn = sign(1/yr, b)
			cs = sn * xr
			sig = math32.Abs(b) * yr
		}
	}
	return cs, sn, sig
}

// G2 applies Givens rotation to (x, y).
// Applies the rotation computed by G1 to the pair (x, y).
// The first product is rounded before the sum (the explicit conversion) so that the result does not depend on which of the
// two products a compiler fuses into the addition: it is the same on every architecture and wherever G2 is inlined.
func G2(cs, sn float32, x, y *float32) {
	xr := float32(cs*(*x)) + sn*(*y)
	*y = -sn*(*x) + cs*(*y)
	*x = xr
}

// Get matrix element at row i, column j (row-major storage)
func getElem(a []float32, ldA, i, j int) float32 {
	return a[i*ldA+j]
}

// Set matrix element at row i, column j (row-major storage)
func setElem(a []float32, ldA, i, j int, val float32) {
	a[i*ldA+j] = val
}

// Swap rows i and j in matrix A (row-major storage)
func swapRows(a []float32, ldA, i, j, N int) {
	for k := 0; k < N; k++ {
		a[i*ldA+k], a[j*ldA+k] = a[j*ldA+k], a[i*ldA+k]
	}
}
