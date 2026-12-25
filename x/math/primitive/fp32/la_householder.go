// Householder transformations: H1 constructs, H2 and H3 apply.

package fp32

import (
	"github.com/chewxy/math32"
)

// H1 constructs a Householder transformation.
// Computes transformation parameter 'up' for Householder reflector
// Input: a contains M × N matrix (row-major, ldA ≥ N)
//
//	col0: column index of the pivot vector
//	lpivot: pivot row index
//	l1: starting row index for transformation
//	rangeVal: regularization parameter for numerical stability (typically 1e30)
//
// Output: up: transformation parameter (returned)
//
//	a: modified (pivot element contains transformation value)
func H1(a []float32, col0, lpivot, l1 int, ldA int, rangeVal float32) (up float32, err error) {
	const one = 1.0
	rangin := one / rangeVal
	var sm, cl, clinv float32

	if lpivot < 0 || lpivot >= l1 || l1*ldA+col0 >= len(a) {
		return 0, nil
	}

	M := len(a) / ldA
	if M == 0 {
		return 0, nil
	}

	if l1 > M {
		l1 = M
	}

	// Construct transformation
	cl = math32.Abs(getElem(a, ldA, lpivot, col0))
	for j := l1; j < M; j++ {
		if j*ldA+col0 < len(a) {
			cl = fmax(cl, math32.Abs(getElem(a, ldA, j, col0)))
		}
	}
	if cl < rangin {
		return 0, nil
	}

	clinv = one / cl
	sm = (getElem(a, ldA, lpivot, col0) * clinv) * (getElem(a, ldA, lpivot, col0) * clinv)
	for j := l1; j < M; j++ {
		if j*ldA+col0 < len(a) {
			val := getElem(a, ldA, j, col0) * clinv
			sm += val * val
		}
	}
	cl *= math32.Sqrt(sm)
	if getElem(a, ldA, lpivot, col0) > 0 {
		cl *= -1
	}
	up = getElem(a, ldA, lpivot, col0) - cl
	setElem(a, ldA, lpivot, col0, cl)
	return up, nil
}

// H2 applies a Householder transformation to a vector.
// Applies transformation I + u*u^T/b to vector zz
// Input: a contains M × N matrix (row-major, ldA ≥ N)
//
//	zz: vector to transform (modified in-place)
//	col0: column index of the pivot vector in a
//	lpivot: pivot row index
//	l1: starting row index for transformation
//	up: transformation parameter from H1
//	rangeVal: regularization parameter
func H2(a, zz []float32, col0, lpivot, l1 int, up float32, ldA int, rangeVal float32) error {
	const one = 1.0
	rangin := one / rangeVal
	var b, sm, cl float32

	if lpivot < 0 || lpivot >= l1 || len(zz) == 0 || lpivot*ldA+col0 >= len(a) {
		return nil
	}

	M := len(a) / ldA
	if M == 0 {
		return nil
	}

	if l1 > M {
		l1 = M
	}
	if len(zz) < M {
		return ErrBadDimensions
	}

	// Apply transformation "I+UU^T/B" to Vector ZZ
	cl = math32.Abs(getElem(a, ldA, lpivot, col0))
	if cl <= rangin {
		return nil
	}

	b = up * getElem(a, ldA, lpivot, col0) // b must be nonpositive here
	if b > -rangin {
		return nil
	}
	b = 1 / b

	i2 := lpivot
	i3 := i2 + 1
	i4 := i3

	sm = zz[i2] * up
	for i := l1; i < M && i3 < len(zz); i++ {
		if i*ldA+col0 < len(a) {
			sm += zz[i3] * getElem(a, ldA, i, col0)
		}
		i3++
	}

	if sm == 0 {
		return nil
	}

	sm *= b
	zz[i2] += sm * up
	for i := l1; i < M && i4 < len(zz); i++ {
		if i*ldA+col0 < len(a) {
			zz[i4] += sm * getElem(a, ldA, i, col0)
		}
		i4++
	}
	return nil
}

// H3 applies a Householder transformation to a matrix column.
// Applies transformation I + u*u^T/b to column col1 of matrix a
// Input: a contains M × N matrix (row-major, ldA ≥ N)
//
//	col0: column index of the pivot vector (contains Householder vector)
//	lpivot: pivot row index
//	l1: starting row index for transformation
//	up: transformation parameter from H1
//	col1: column index to transform
//	rangeVal: regularization parameter
//
// Output: a: column col1 is transformed in-place
func H3(a []float32, col0, lpivot, l1 int, up float32, col1 int, ldA int, rangeVal float32) error {
	const one = 1.0
	rangin := one / rangeVal
	var b, sm, cl float32

	if lpivot < 0 || lpivot >= l1 || lpivot*ldA+col0 >= len(a) || lpivot*ldA+col1 >= len(a) {
		return nil
	}

	M := len(a) / ldA
	if M == 0 {
		return nil
	}

	if l1 > M {
		l1 = M
	}

	cl = math32.Abs(getElem(a, ldA, lpivot, col0))
	if cl <= rangin {
		return nil
	}

	// Apply transformation "I+UU^T/B" to Column col1
	b = up * getElem(a, ldA, lpivot, col0) // b must be nonpositive here
	if b > -rangin {
		return nil
	}
	b = 1 / b

	i2 := lpivot
	i3 := i2 + 1
	i4 := i3

	sm = getElem(a, ldA, i2, col1) * up
	for i := l1; i < M; i++ {
		if i*ldA+col0 < len(a) && i*ldA+col1 < len(a) {
			sm += getElem(a, ldA, i3, col1) * getElem(a, ldA, i, col0)
		}
		i3++
	}

	if sm == 0 {
		return nil
	}

	sm *= b
	setElem(a, ldA, i2, col1, getElem(a, ldA, i2, col1)+sm*up)
	for i := l1; i < M; i++ {
		if i*ldA+col0 < len(a) && i*ldA+col1 < len(a) {
			val := getElem(a, ldA, i4, col1) + sm*getElem(a, ldA, i, col0)
			setElem(a, ldA, i4, col1, val)
		}
		i4++
	}
	return nil
}
