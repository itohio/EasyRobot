// QR factorisation, Q reconstruction and the pseudo-inverse.

package fp32

import (
	"github.com/chewxy/math32"
)

// Geqrf is GEQRF: it computes the QR decomposition A = Q * R by Householder reflections (the LAPACK layout).
// On input: a contains M × N matrix (row-major, ldA ≥ N)
// On output: a contains R in the upper triangular part (min(M,N) × N, the part below the diagonal is not R) and, below the
// diagonal of column k, the Householder vector v_k without its leading 1 (H_k = I - tau_k * v_k * v_k^T, with v_k[k] = 1)
//
//	tau contains the scalar factors tau_k = 2/(v_k^T v_k), or 0 where the column below the diagonal is already zero
//	(H_k = I); length min(M,N)
//
// Q = H_0 H_1 ... H_(min(M,N)-1) is M × M orthogonal; Orgqr builds it.
func Geqrf(a []float32, tau []float32, ldA, M, N int) error {
	if M <= 0 || N <= 0 {
		return ErrBadDimensions
	}
	if len(a) < M*ldA {
		return ErrBadDimensions
	}
	minMN := imin(M, N)
	if len(tau) < minMN {
		return ErrBadDimensions
	}

	for k := 0; k < minMN; k++ {
		alpha := getElem(a, ldA, k, k)
		// Norm of the part of column k below the diagonal
		xnorm := float32(0)
		if k+1 < M {
			xnorm = Nrm2(a[(k+1)*ldA+k:], ldA, M-k-1)
		}
		if xnorm == 0 {
			tau[k] = 0 // nothing to eliminate: H_k = I, R[k][k] stays alpha
			continue
		}

		// beta = -sign(alpha) * ||(alpha, x)||: the reflection maps the column to (beta, 0, ..., 0)
		beta := -sign(math32.Hypot(alpha, xnorm), alpha)
		tau[k] = (beta - alpha) / beta
		inv := 1 / (alpha - beta)
		for i := k + 1; i < M; i++ {
			setElem(a, ldA, i, k, getElem(a, ldA, i, k)*inv)
		}
		setElem(a, ldA, k, k, beta)

		// Apply H_k to the remaining columns: a[:,j] -= tau * v * (v^T a[:,j]), with v[k] = 1
		for j := k + 1; j < N; j++ {
			w := getElem(a, ldA, k, j)
			for i := k + 1; i < M; i++ {
				w += getElem(a, ldA, i, k) * getElem(a, ldA, i, j)
			}
			w *= tau[k]
			setElem(a, ldA, k, j, getElem(a, ldA, k, j)-w)
			for i := k + 1; i < M; i++ {
				setElem(a, ldA, i, j, getElem(a, ldA, i, j)-w*getElem(a, ldA, i, k))
			}
		}
	}

	return nil
}

// Orgqr is ORGQR: it generates the orthogonal matrix Q = H_0 ... H_(K-1) from the output of GEQRF.
// Input: a (the Householder vectors below its diagonal) and tau from GEQRF
// Output: q contains M × M orthogonal matrix Q
// The reflectors are rebuilt from the vectors in a (a reflector is determined by its vector), so a tau that was not kept
// whole (the last one, or a zero) does not change Q; a column of a with nothing below its diagonal is the identity.
func Orgqr(q, a []float32, tau []float32, ldA, ldQ, M, N, K int) error {
	if M <= 0 || N <= 0 || K <= 0 {
		return ErrBadDimensions
	}
	if len(a) < M*ldA {
		return ErrBadDimensions
	}
	if len(q) < M*ldQ {
		return ErrBadDimensions
	}
	minMN := imin(M, N)
	if len(tau) < minMN {
		return ErrBadDimensions
	}

	// Initialize Q as identity matrix
	for i := 0; i < M; i++ {
		for j := 0; j < M; j++ {
			if i == j {
				setElem(q, ldQ, i, j, 1.0)
			} else {
				setElem(q, ldQ, i, j, 0.0)
			}
		}
	}

	// Q = H_0 ... H_(K-1): apply H_(K-1) first, to the identity
	K = imin(K, minMN)
	for k := K - 1; k >= 0; k-- {
		// v[k] = 1, v[i] = a[i][k] below it
		vNormSq := float32(1.0)
		for i := k + 1; i < M; i++ {
			val := getElem(a, ldA, i, k)
			vNormSq += val * val
		}
		if vNormSq == 1 {
			continue // v = e_k: H_k = I
		}
		tauK := 2 / vNormSq

		// Columns k..M-1 of Q: x -= tau * v * (v^T x)
		for j := k; j < M; j++ {
			sum := getElem(q, ldQ, k, j)
			for i := k + 1; i < M; i++ {
				sum += getElem(a, ldA, i, k) * getElem(q, ldQ, i, j)
			}
			sum *= tauK
			setElem(q, ldQ, k, j, getElem(q, ldQ, k, j)-sum)
			for i := k + 1; i < M; i++ {
				setElem(q, ldQ, i, j, getElem(q, ldQ, i, j)-sum*getElem(a, ldA, i, k))
			}
		}
	}

	return nil
}

// Gepseu is GEPSEU: it computes the Moore-Penrose pseudo-inverse A^+.
// A^+ = V * Σ^+ * U^T where Σ^+ is pseudo-inverse of diagonal matrix
// Input: a contains M × N matrix
// Output: aPinv contains N × M pseudo-inverse (row-major, ldApinv ≥ M)
// Algorithm: Uses GESVD for full SVD-based implementation
func Gepseu(aPinv, a []float32, ldA, ldApinv, M, N int) error {
	if M <= 0 || N <= 0 {
		return ErrBadDimensions
	}
	if len(a) < M*ldA {
		return ErrBadDimensions
	}
	if len(aPinv) < N*ldApinv {
		return ErrBadDimensions
	}

	minMN := imin(M, N)

	// Allocate working matrices for SVD
	u := Pool.Get(M * M)
	defer Pool.Put(u)
	s := Pool.Get(N) // Singular values vector - allocate N even though only minMN are used
	defer Pool.Put(s)
	vtBuf := Pool.Get(N * N)
	defer Pool.Put(vtBuf)
	ldU := M
	ldVt := N

	// Compute SVD: A = U * Σ * V^T
	// Note: Gesvd returns V (not V^T) in vt
	if err := Gesvd(u, s, vtBuf, a, ldA, ldU, ldVt, M, N); err != nil {
		return err
	}

	// Transpose V to get V^T (pseudo-inverse expects V^T, consistent with svd.go)
	vTemp := Pool.Get(N * N)
	defer Pool.Put(vTemp)
	for i := 0; i < N; i++ {
		for j := 0; j < N; j++ {
			vTemp[i*N+j] = getElem(vtBuf, ldVt, j, i) // V^T[i][j] = V[j][i]
		}
	}
	vt := vTemp
	// ldVt stays N since it's still N×N

	// Tolerance for singular values (treat values below this as zero)
	const tol = float32(1e-10)

	// Compute pseudo-inverse: A^+ = V * Σ^+ * U^T
	// where Σ^+[i] = 1/s[i] if |s[i]| > tol, else 0
	// A^+[i,j] = sum_k (V[i,k] * Σ^+[k] * U[j,k])
	// Since vt now contains V^T, we use vt[k][i] = V^T[k][i] = V[i][k]
	for i := 0; i < N; i++ {
		for j := 0; j < M; j++ {
			var sum float32 = 0.0
			for k := 0; k < minMN; k++ {
				if math32.Abs(s[k]) > tol {
					// A^+[i,j] = V[i,k] * (1/s[k]) * U[j,k]
					// vt[k][i] = V^T[k][i] = V[i][k]
					vik := getElem(vt, ldVt, k, i) // V^T[k][i] = V[i][k]
					ujk := getElem(u, ldU, j, k)   // U[j][k]
					sum += vik * (1.0 / s[k]) * ujk
				}
			}
			setElem(aPinv, ldApinv, i, j, sum)
		}
	}

	return nil
}
