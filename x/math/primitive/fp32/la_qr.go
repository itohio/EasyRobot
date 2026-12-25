// QR factorisation, Q reconstruction and the pseudo-inverse.

package fp32

import (
	"github.com/chewxy/math32"
)

// Geqrf is GEQRF: it computes the QR decomposition A = Q * R.
// On input: a contains M × N matrix
// On output: a contains R in upper triangular part and Householder vectors below diagonal
//
//	tau contains scalar factors for Householder vectors (length min(M,N))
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

	var k, i, j int
	var scale, sigma, sum, tauVal float32

	// Householder transformations
	for k = 0; k < minMN-1; k++ {
		// Find scale factor
		scale = 0.0
		for i = k; i < M; i++ {
			val := math32.Abs(getElem(a, ldA, i, k))
			scale = fmax(scale, val)
		}

		if scale == 0.0 {
			// Singular case
			tau[k] = 0.0
		} else {
			// Normalize column k
			for i = k; i < M; i++ {
				val := getElem(a, ldA, i, k) / scale
				setElem(a, ldA, i, k, val)
			}

			// Compute sigma
			sum = 0.0
			for i = k; i < M; i++ {
				val := getElem(a, ldA, i, k)
				sum += val * val
			}
			sigma = sign(math32.Sqrt(sum), getElem(a, ldA, k, k))
			setElem(a, ldA, k, k, getElem(a, ldA, k, k)+sigma)
			tau[k] = sigma * getElem(a, ldA, k, k)

			// Apply transformation to remaining columns
			for j = k + 1; j < N; j++ {
				sum = 0.0
				for i = k; i < M; i++ {
					sum += getElem(a, ldA, i, k) * getElem(a, ldA, i, j)
				}
				tauVal = sum / tau[k]
				for i = k; i < M; i++ {
					val := getElem(a, ldA, i, j) - tauVal*getElem(a, ldA, i, k)
					setElem(a, ldA, i, j, val)
				}
			}

			// Restore scale
			for i = k; i < M; i++ {
				val := getElem(a, ldA, i, k) * scale
				setElem(a, ldA, i, k, val)
			}
			setElem(a, ldA, k, k, -scale*sigma)
		}
	}

	// Last column for rectangular matrices
	if M >= N && k == N-1 {
		tau[k] = 0.0
	}

	return nil
}

// Orgqr is ORGQR: it generates the orthogonal matrix Q from the QR decomposition.
// Input: a and tau from GEQRF
// Output: q contains M × M orthogonal matrix Q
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

	var i, j, k int
	var sum, tauVal float32

	// Initialize Q as identity matrix
	for i = 0; i < M; i++ {
		for j = 0; j < M; j++ {
			if i == j {
				setElem(q, ldQ, i, j, 1.0)
			} else {
				setElem(q, ldQ, i, j, 0.0)
			}
		}
	}

	// Apply Householder transformations from right to left
	K = imin(K, minMN)
	for k = K - 1; k >= 0; k-- {
		if tau[k] != 0.0 {
			// Apply Householder transformation: H = I - tau * v * v^T
			// Standard LAPACK formula: x_new = x - v * (v^T * x) * (2 / (v^T * v))
			// Compute v^T * v (norm squared of Householder vector)
			vNormSq := float32(0.0)
			for i = k; i < M; i++ {
				val := getElem(a, ldA, i, k)
				vNormSq += val * val
			}

			if vNormSq > 0.0 {
				// Apply transformation to columns k to M-1 of Q
				tauNorm := 2.0 / vNormSq
				for j = k; j < M; j++ {
					sum = 0.0
					for i = k; i < M; i++ {
						sum += getElem(a, ldA, i, k) * getElem(q, ldQ, i, j)
					}
					tauVal = sum * tauNorm
					for i = k; i < M; i++ {
						val := getElem(q, ldQ, i, j) - tauVal*getElem(a, ldA, i, k)
						setElem(q, ldQ, i, j, val)
					}
				}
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
