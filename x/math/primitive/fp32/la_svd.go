// Singular value decomposition.

package fp32

import (
	"github.com/chewxy/math32"
)

// Gesvd is GESVD: it computes the SVD decomposition A = U * Σ * V^T.
// On input: a contains M × N matrix
// On output: u contains M × M left singular vectors (row-major, ldU ≥ M)
//
//	s contains min(M,N) singular values (not sorted)
//	vt contains the N × N right singular vectors V (not V^T), row-major, ldVt ≥ N
//
// Algorithm: Golub-Reinsch (Householder bidiagonalization + QR iteration)
// Reference: Numerical Recipes in C, W. H. Press et al.
// Gesvd computes Singular Value Decomposition using Golub-Reinsch algorithm.
// A = U * S * V^T where:
//   - A is M×N (input matrix, row-major, ldA >= N)
//   - U is M×M (left singular vectors, row-major, ldU >= M)
//   - S is N (singular values, only first min(M,N) are meaningful)
//   - vt is N×N and holds V (the right singular vectors, not transposed; row-major, ldVt >= N)
//
// REQUIREMENT: M >= N (rows >= cols). The algorithm does not support M < N.
// For M < N cases, transpose the input matrix first.
func Gesvd(u, s, vt, a []float32, ldA, ldU, ldVt, M, N int) error {
	if M <= 0 || N <= 0 {
		return ErrBadDimensions
	}
	// Golub-Reinsch algorithm requires M >= N
	if M < N {
		return ErrBadDimensions // M < N not supported
	}
	if len(a) < M*ldA || len(u) < M*ldU || len(s) < N || len(vt) < N*ldVt {
		return ErrBadDimensions
	}

	// Create working copy of matrix A (since we modify it)
	// Work matrix will be used for bidiagonalization - needs M rows and N columns
	work := Pool.Get(M * N)
	defer Pool.Put(work)
	for i := 0; i < M; i++ {
		for j := 0; j < N; j++ {
			setElem(work, N, i, j, getElem(a, ldA, i, j))
		}
	}

	// Working vector for bidiagonalization
	rv1 := Pool.Get(N)
	defer Pool.Put(rv1)

	// Vt will accumulate transformations
	for i := 0; i < N; i++ {
		for j := 0; j < N; j++ {
			setElem(vt, ldVt, i, j, 0.0)
		}
	}

	st := svdState{work: work, s: s, rv1: rv1, vt: vt, m: M, n: N, ldVt: ldVt}
	st.bidiagonalize()
	st.accumulateV()
	st.accumulateU()
	if err := st.diagonalize(); err != nil {
		return err
	}
	copyLeftVectors(u, ldU, work, M, N)
	return nil
}

// svdState is the working state of Gesvd. work is the M x N matrix that holds A, then the
// bidiagonalizing reflections, then U; s the diagonal and rv1 the superdiagonal of the
// bidiagonal form; vt accumulates V.
type svdState struct {
	work, s, rv1, vt []float32
	m, n, ldVt       int
	anorm            float32
}

// bidiagonalize reduces work to bidiagonal form (s, rv1) by Householder reflections from the
// left (columns) and the right (rows) and records the matrix norm in anorm.
func (st *svdState) bidiagonalize() {
	var g, scale float32
	for i := 0; i < st.n; i++ {
		st.rv1[i] = scale * g
		g, scale = st.reflectColumn(i)
		st.s[i] = scale * g
		g, scale = st.reflectRow(i)
		st.anorm = fmax(st.anorm, math32.Abs(st.s[i])+math32.Abs(st.rv1[i]))
	}
}

// reflectColumn zeroes column i below the diagonal and applies the reflection to the columns on
// its right. It returns the reflection's g and the column's scale (zero when i >= M).
func (st *svdState) reflectColumn(i int) (g, scale float32) {
	work, n, m := st.work, st.n, st.m
	if i >= m {
		return 0, 0
	}
	l := i + 1
	for k := i; k < m; k++ {
		scale += math32.Abs(getElem(work, n, k, i))
	}
	if scale == 0.0 {
		return 0, scale
	}
	var sVal float32
	for k := i; k < m; k++ {
		val := getElem(work, n, k, i) / scale
		setElem(work, n, k, i, val)
		sVal += val * val
	}
	f := getElem(work, n, i, i)
	g = -sign(math32.Sqrt(sVal), f)
	h := f*g - sVal
	setElem(work, n, i, i, f-g)
	for j := l; j < n; j++ {
		sVal = 0.0
		for k := i; k < m; k++ {
			sVal += getElem(work, n, k, i) * getElem(work, n, k, j)
		}
		f = sVal / h
		for k := i; k < m; k++ {
			val := getElem(work, n, k, j) + f*getElem(work, n, k, i)
			setElem(work, n, k, j, val)
		}
	}
	for k := i; k < m; k++ {
		val := getElem(work, n, k, i) * scale
		setElem(work, n, k, i, val)
	}
	return g, scale
}

// reflectRow zeroes row i to the right of the superdiagonal and applies the reflection to the
// rows below it. It returns the reflection's g and the row's scale (zero when there is no
// row to reflect: i >= M or the last column).
func (st *svdState) reflectRow(i int) (g, scale float32) {
	work, n, m, rv1 := st.work, st.n, st.m, st.rv1
	if i >= m || i == n-1 {
		return 0, 0
	}
	l := i + 1
	for k := l; k < n; k++ {
		scale += math32.Abs(getElem(work, n, i, k))
	}
	if scale == 0.0 {
		return 0, scale
	}
	var sVal float32
	for k := l; k < n; k++ {
		val := getElem(work, n, i, k) / scale
		setElem(work, n, i, k, val)
		sVal += val * val
	}
	f := getElem(work, n, i, l)
	g = -sign(math32.Sqrt(sVal), f)
	h := f*g - sVal
	setElem(work, n, i, l, f-g)
	for k := l; k < n; k++ {
		rv1[k] = getElem(work, n, i, k) / h
	}
	for j := l; j < m; j++ {
		sVal = 0.0
		for k := l; k < n; k++ {
			sVal += getElem(work, n, j, k) * getElem(work, n, i, k)
		}
		for k := l; k < n; k++ {
			val := getElem(work, n, j, k) + sVal*rv1[k]
			setElem(work, n, j, k, val)
		}
	}
	for k := l; k < n; k++ {
		val := getElem(work, n, i, k) * scale
		setElem(work, n, i, k, val)
	}
	return g, scale
}

// accumulateV builds the right-hand transformation V in vt from the row reflections.
func (st *svdState) accumulateV() {
	work, vt, n, ldVt, rv1 := st.work, st.vt, st.n, st.ldVt, st.rv1
	var g float32
	l := n
	for i := n - 1; i >= 0; i-- {
		if i < n-1 {
			if g != 0.0 {
				for j := l; j < n; j++ {
					val := (getElem(work, n, i, j) / getElem(work, n, i, l)) / g
					setElem(vt, ldVt, j, i, val)
				}
				for j := l; j < n; j++ {
					var sVal float32
					for k := l; k < n; k++ {
						sVal += getElem(work, n, i, k) * getElem(vt, ldVt, k, j)
					}
					for k := l; k < n; k++ {
						val := getElem(vt, ldVt, k, j) + sVal*getElem(vt, ldVt, k, i)
						setElem(vt, ldVt, k, j, val)
					}
				}
			}
			for j := l; j < n; j++ {
				setElem(vt, ldVt, i, j, 0.0)
				setElem(vt, ldVt, j, i, 0.0)
			}
		}
		setElem(vt, ldVt, i, i, 1.0)
		g = rv1[i]
		l = i
	}
}

// accumulateU builds the left-hand transformation U in work (M x N) from the column reflections.
func (st *svdState) accumulateU() {
	work, n, m := st.work, st.n, st.m
	for i := imin(m, n) - 1; i >= 0; i-- {
		l := i + 1
		g := st.s[i]
		for j := l; j < n; j++ {
			setElem(work, n, i, j, 0.0)
		}
		if g != 0.0 {
			g = 1.0 / g
			for j := l; j < n; j++ {
				var sVal float32
				for k := l; k < m; k++ {
					sVal += getElem(work, n, k, i) * getElem(work, n, k, j)
				}
				f := (sVal / getElem(work, n, i, i)) * g
				for k := i; k < m; k++ {
					val := getElem(work, n, k, j) + f*getElem(work, n, k, i)
					setElem(work, n, k, j, val)
				}
			}
			for j := i; j < m; j++ {
				val := getElem(work, n, j, i) * g
				setElem(work, n, j, i, val)
			}
		} else {
			for j := i; j < m; j++ {
				setElem(work, n, j, i, 0.0)
			}
		}
		val := getElem(work, n, i, i) + 1.0
		setElem(work, n, i, i, val)
	}
}

// diagonalize reduces the bidiagonal form to the diagonal one, one singular value at a time
// from the last: it cancels a negligible superdiagonal entry or runs QR sweeps until the
// entry converges, and makes the value non-negative.
//
// Three sums of two products (in cancel and qrSweep) round one product with an explicit
// conversion. arm64 fuses one product of such a sum into the addition and which one depends on
// the code around it; the conversions keep the results the ones the single-function form gave.
func (st *svdState) diagonalize() error {
	const maxIterations = 30
	for k := st.n - 1; k >= 0; k-- {
		for its := 1; its <= maxIterations; its++ {
			l, nm, flag := st.findSplit(k)
			if flag {
				st.cancel(l, k, nm)
			}
			z := st.s[k]
			if l == k {
				if z < 0.0 {
					st.negate(k, z)
				}
				break
			}
			if its == maxIterations {
				return ErrMaxIterations
			}
			st.qrSweep(l, k, z)
		}
	}
	return nil
}

// findSplit finds the largest l <= k at which the superdiagonal entry rv1[l] is negligible
// (the matrix splits there). flag is true when the diagonal entry before it (nm = l-1) must
// first be cancelled.
func (st *svdState) findSplit(k int) (l, nm int, flag bool) {
	flag = true
	for l = k; l >= 0; l-- {
		nm = l - 1
		if float32(math32.Abs(st.rv1[l])+st.anorm) == st.anorm {
			flag = false
			break
		}
		if nm >= 0 && float32(math32.Abs(st.s[nm])+st.anorm) == st.anorm {
			break
		}
	}
	return l, nm, flag
}

// cancel zeroes rv1[l] when s[nm] is negligible, by rotations against the columns nm and l..k of U.
func (st *svdState) cancel(l, k, nm int) {
	c := float32(0.0)
	sVal := float32(1.0)
	for i := l; i <= k; i++ {
		f := sVal * st.rv1[i]
		st.rv1[i] = c * st.rv1[i]
		if float32(math32.Abs(f)+st.anorm) == st.anorm {
			break
		}
		g := st.s[i]
		h := pytag(f, g)
		st.s[i] = h
		h = 1.0 / h
		c = g * h
		sVal = -f * h
		for j := 0; j < st.m; j++ {
			y := getElem(st.work, st.n, j, nm)
			z := getElem(st.work, st.n, j, i)
			setElem(st.work, st.n, j, nm, y*c+float32(z*sVal))
			setElem(st.work, st.n, j, i, z*c-y*sVal)
		}
	}
}

// negate makes the singular value k non-negative: z is its (negative) value, and column k of V flips sign.
func (st *svdState) negate(k int, z float32) {
	st.s[k] = -z
	for j := 0; j < st.n; j++ {
		val := getElem(st.vt, st.ldVt, j, k)
		setElem(st.vt, st.ldVt, j, k, -val)
	}
}

// qrSweep is one shifted QR step on the unreduced block l..k of the bidiagonal form, with the
// rotations applied to V (vt) and U (work). z is s[k].
func (st *svdState) qrSweep(l, k int, z float32) {
	s, rv1 := st.s, st.rv1
	x := s[l]
	nm := k - 1
	y := s[nm]
	g := rv1[nm]
	h := rv1[k]
	f := (float32((y-z)*(y+z)) + (g-h)*(g+h)) / (2.0 * h * y)
	g = pytag(f, 1.0)
	f = ((x-z)*(x+z) + h*((y/(f+sign(g, f)))-h)) / x
	c := float32(1.0)
	sVal := float32(1.0)
	for j := l; j < nm+1; j++ {
		i := j + 1
		g = rv1[i]
		y = s[i]
		h = sVal * g
		g = c * g
		z = pytag(f, h)
		rv1[j] = z
		c = f / z
		sVal = h / z
		f = x*c + float32(g*sVal)
		g = g*c - x*sVal
		h = y * sVal
		y *= c
		for jj := 0; jj < st.n; jj++ {
			x = getElem(st.vt, st.ldVt, jj, j)
			z = getElem(st.vt, st.ldVt, jj, i)
			setElem(st.vt, st.ldVt, jj, j, x*c+z*sVal)
			setElem(st.vt, st.ldVt, jj, i, z*c-x*sVal)
		}
		z = pytag(f, h)
		s[j] = z
		// Rotation can be arbitrary if z = 0
		if z != 0.0 {
			z = 1.0 / z
			c = f * z
			sVal = h * z
		}
		f = c*g + sVal*y
		x = c*y - sVal*g
		for jj := 0; jj < st.m; jj++ {
			y = getElem(st.work, st.n, jj, j)
			z = getElem(st.work, st.n, jj, i)
			setElem(st.work, st.n, jj, j, y*c+z*sVal)
			setElem(st.work, st.n, jj, i, z*c-y*sVal)
		}
	}
	rv1[l] = 0.0
	rv1[k] = f
	s[k] = x
}

// copyLeftVectors copies the accumulated U (work, M x N) into u (M x M) and, for M > N,
// completes the columns N..M-1 to an orthonormal basis by Gram-Schmidt on the standard basis.
func copyLeftVectors(u []float32, ldU int, work []float32, M, N int) {
	for i := 0; i < M; i++ {
		for j := 0; j < N && j < M; j++ {
			setElem(u, ldU, i, j, getElem(work, N, i, j))
		}
	}
	for j := N; j < M; j++ {
		completeColumn(u, ldU, M, j)
	}
}

// completeColumn sets column j of u (M rows) to the standard basis vector e_j made orthogonal
// to the columns before it and normalized.
func completeColumn(u []float32, ldU, M, j int) {
	for k := 0; k < M; k++ {
		if k == j {
			setElem(u, ldU, k, j, 1.0)
		} else {
			setElem(u, ldU, k, j, 0.0)
		}
	}
	// Subtract projections onto previous columns
	for k := 0; k < j; k++ {
		var dot float32
		for l := 0; l < M; l++ {
			dot += getElem(u, ldU, l, j) * getElem(u, ldU, l, k)
		}
		for l := 0; l < M; l++ {
			val := getElem(u, ldU, l, j) - dot*getElem(u, ldU, l, k)
			setElem(u, ldU, l, j, val)
		}
	}
	// Normalize
	var norm float32
	for k := 0; k < M; k++ {
		val := getElem(u, ldU, k, j)
		norm += val * val
	}
	norm = math32.Sqrt(norm)
	if norm > 0.0 {
		for k := 0; k < M; k++ {
			val := getElem(u, ldU, k, j) / norm
			setElem(u, ldU, k, j, val)
		}
	}
}
