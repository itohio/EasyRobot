package fp32

// Gemm_NN computes: C = alpha*A*B + beta*C (neither transposed)
// This is BLAS GEMM_NN operation
// A: M × K matrix (row-major, ldA ≥ K)
// B: K × N matrix (row-major, ldB ≥ N)
// C: M × N matrix (row-major, ldC ≥ N)
// Result: C = alpha*A*B + beta*C
func Gemm_NN(c, a, b []float32, ldC, ldA, ldB, M, N, K int, alpha, beta float32) {
	if M == 0 || N == 0 {
		return
	}

	// Scale C by beta first
	if beta != 1.0 {
		if beta == 0.0 {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] = 0
				}
			}
		} else {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] *= beta
				}
			}
		}
	}

	// If alpha is zero, or the inner size K is 0 (the product is 0), C is just beta*C: done
	if alpha == 0.0 || K == 0 {
		return
	}

	for i := range M {
		aRow := a[i*ldA:]
		aRow = aRow[:K]
		cRow := c[i*ldC:]
		cRow = cRow[:N]

		for j := range cRow {
			sum := float32(0.0)
			pb := j

			k := 0
			for k+4 <= K {
				sum += aRow[k] * b[pb]
				sum += aRow[k+1] * b[pb+ldB]
				sum += aRow[k+2] * b[pb+2*ldB]
				sum += aRow[k+3] * b[pb+3*ldB]
				pb += 4 * ldB
				k += 4
			}

			for ; k < K; k++ {
				sum += aRow[k] * b[pb]
				pb += ldB
			}

			cRow[j] += alpha * sum
		}
	}
}

// Gemm_NT computes: C = alpha*A*B^T + beta*C (B transposed)
// This is BLAS GEMM_NT operation
// A: M × K matrix (row-major, ldA ≥ K)
// B: N × K matrix (row-major, ldB ≥ K), but we treat it as B^T which is K × N
// C: M × N matrix (row-major, ldC ≥ N)
// Result: C = alpha*A*B^T + beta*C
func Gemm_NT(c, a, b []float32, ldC, ldA, ldB, M, N, K int, alpha, beta float32) {
	if M == 0 || N == 0 {
		return
	}

	// Scale C by beta first
	if beta != 1.0 {
		if beta == 0.0 {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] = 0
				}
			}
		} else {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] *= beta
				}
			}
		}
	}

	// If alpha is zero, or the inner size K is 0 (the product is 0), C is just beta*C: done
	if alpha == 0.0 || K == 0 {
		return
	}

	// Compute C = alpha*A*B^T + beta*C
	for i := 0; i < M; i++ {
		aRow := a[i*ldA:]
		aRow = aRow[:K]
		cRow := c[i*ldC:]
		cRow = cRow[:N]

		for j := 0; j < N; j++ {
			bRow := b[j*ldB:]
			bRow = bRow[:K]

			sum := float32(0.0)
			k := 0
			for k+4 <= K {
				sum += aRow[k] * bRow[k]
				sum += aRow[k+1] * bRow[k+1]
				sum += aRow[k+2] * bRow[k+2]
				sum += aRow[k+3] * bRow[k+3]
				k += 4
			}
			for ; k < K; k++ {
				sum += aRow[k] * bRow[k]
			}

			cRow[j] += alpha * sum
		}
	}
}

// Gemm_TN computes: C = alpha*A^T*B + beta*C (A transposed)
// This is BLAS GEMM_TN operation
// A: K × M matrix (row-major, ldA ≥ M), but we treat it as A^T which is M × K
// B: K × N matrix (row-major, ldB ≥ N)
// C: M × N matrix (row-major, ldC ≥ N)
// Result: C = alpha*A^T*B + beta*C
func Gemm_TN(c, a, b []float32, ldC, ldA, ldB, M, N, K int, alpha, beta float32) {
	if M == 0 || N == 0 {
		return
	}

	// Scale C by beta first
	if beta != 1.0 {
		if beta == 0.0 {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] = 0
				}
			}
		} else {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] *= beta
				}
			}
		}
	}

	// If alpha is zero, or the inner size K is 0 (the product is 0), C is just beta*C: done
	if alpha == 0.0 || K == 0 {
		return
	}

	// Compute C = alpha*A^T*B + beta*C
	// C[i][j] = alpha * sum_k(A^T[i][k] * B[k][j]) + beta * C[i][j]
	// A^T[i][k] = A[k][i] = a[k*ldA + i]
	for i := 0; i < M; i++ {
		cRow := c[i*ldC:]
		cRow = cRow[:N]

		for j := 0; j < N; j++ {
			sum := float32(0.0)
			pb := j

			k := 0
			for k+4 <= K {
				sum += a[k*ldA+i] * b[pb]
				sum += a[(k+1)*ldA+i] * b[pb+ldB]
				sum += a[(k+2)*ldA+i] * b[pb+2*ldB]
				sum += a[(k+3)*ldA+i] * b[pb+3*ldB]
				pb += 4 * ldB
				k += 4
			}
			for ; k < K; k++ {
				sum += a[k*ldA+i] * b[pb]
				pb += ldB
			}

			cRow[j] += alpha * sum
		}
	}
}

// Gemm_TT computes: C = alpha*A^T*B^T + beta*C (both transposed)
// This is BLAS GEMM_TT operation
// A: K × M matrix (row-major, ldA ≥ M), but we treat it as A^T which is M × K
// B: N × K matrix (row-major, ldB ≥ K), but we treat it as B^T which is K × N
// C: M × N matrix (row-major, ldC ≥ N)
// Result: C = alpha*A^T*B^T + beta*C
func Gemm_TT(c, a, b []float32, ldC, ldA, ldB, M, N, K int, alpha, beta float32) {
	if M == 0 || N == 0 {
		return
	}

	// Scale C by beta first
	if beta != 1.0 {
		if beta == 0.0 {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] = 0
				}
			}
		} else {
			for i := 0; i < M; i++ {
				pc := i * ldC
				for j := 0; j < N; j++ {
					c[pc+j] *= beta
				}
			}
		}
	}

	// If alpha is zero, or the inner size K is 0 (the product is 0), C is just beta*C: done
	if alpha == 0.0 || K == 0 {
		return
	}

	// Compute C = alpha*A^T*B^T + beta*C
	for i := 0; i < M; i++ {
		cRow := c[i*ldC:]
		cRow = cRow[:N]

		for j := 0; j < N; j++ {
			bRow := b[j*ldB:]
			bRow = bRow[:K]

			sum := float32(0.0)
			k := 0
			for k+4 <= K {
				sum += a[k*ldA+i] * bRow[k]
				sum += a[(k+1)*ldA+i] * bRow[k+1]
				sum += a[(k+2)*ldA+i] * bRow[k+2]
				sum += a[(k+3)*ldA+i] * bRow[k+3]
				k += 4
			}
			for ; k < K; k++ {
				sum += a[k*ldA+i] * bRow[k]
			}

			cRow[j] += alpha * sum
		}
	}
}

// Syrk computes: C = alpha*A*A^T + beta*C (symmetric rank-k update)
// This is BLAS SYRK operation
// A: N × K matrix (row-major, ldA ≥ K)
// C: N × N symmetric matrix (row-major, ldC ≥ N, updated in-place)
// uplo: 'U' for upper triangle, 'L' for lower triangle
// Result: C = alpha*A*A^T + beta*C
func Syrk(c, a []float32, ldC, ldA, N, K int, alpha, beta float32, uplo byte) {
	if N == 0 {
		return
	}

	// Scale C by beta first
	if beta != 1.0 {
		if beta == 0.0 {
			if uplo == 'U' || uplo == 'u' {
				for i := 0; i < N; i++ {
					pc := i * ldC
					for j := i; j < N; j++ {
						c[pc+j] = 0
					}
				}
			} else {
				for i := 0; i < N; i++ {
					pc := i * ldC
					for j := 0; j <= i; j++ {
						c[pc+j] = 0
					}
				}
			}
		} else {
			if uplo == 'U' || uplo == 'u' {
				for i := 0; i < N; i++ {
					pc := i * ldC
					for j := i; j < N; j++ {
						c[pc+j] *= beta
					}
				}
			} else {
				for i := 0; i < N; i++ {
					pc := i * ldC
					for j := 0; j <= i; j++ {
						c[pc+j] *= beta
					}
				}
			}
		}
	}

	// If alpha is zero, or the inner size K is 0 (the product is 0), C is just beta*C: done
	if alpha == 0.0 || K == 0 {
		return
	}

	// Compute C = alpha*A*A^T + beta*C
	// C[i][j] = alpha * sum_k(A[i][k] * A[j][k]) + beta * C[i][j]
	if uplo == 'U' || uplo == 'u' {
		// Upper triangle
		for i := 0; i < N; i++ {
			pc := i * ldC
			pa_i := i * ldA
			for j := i; j < N; j++ {
				pa_j := j * ldA
				sum := float32(0.0)
				for k := 0; k < K; k++ {
					sum += a[pa_i+k] * a[pa_j+k]
				}
				c[pc+j] += alpha * sum
			}
		}
	} else {
		// Lower triangle
		for i := 0; i < N; i++ {
			pc := i * ldC
			pa_i := i * ldA
			for j := 0; j <= i; j++ {
				pa_j := j * ldA
				sum := float32(0.0)
				for k := 0; k < K; k++ {
					sum += a[pa_i+k] * a[pa_j+k]
				}
				c[pc+j] += alpha * sum
			}
		}
	}
}

// Trmm computes: C = alpha*op(A)*B + beta*C for side 'L', and C = alpha*B*op(A) + beta*C for side 'R'
// (triangular matrix-matrix multiply). This is BLAS TRMM with the product added to beta*C.
// A: triangular, M × M for side 'L' and N × N for side 'R' (row-major, ldA ≥ its order); only the triangle named by uplo is
// read, and with diag 'U' the diagonal is taken as 1 and not read.
// B: M × N matrix (row-major, ldB ≥ N)
// C: M × N matrix (row-major, ldC ≥ N)
// side: 'L' for left (op(A)*B), 'R' for right (B*op(A))
// uplo: 'U' for the upper triangle, 'L' for the lower triangle
// trans: 'N' for op(A) = A, 'T' for op(A) = Aᵀ
// diag: 'N' for a non-unit diagonal, 'U' for a unit diagonal
func Trmm(c, a, b []float32, ldC, ldA, ldB, M, N int, alpha, beta float32, side, uplo, trans, diag byte) {
	if M == 0 || N == 0 {
		return
	}

	// Scale C by beta first
	if beta != 1.0 {
		for i := 0; i < M; i++ {
			pc := i * ldC
			for j := 0; j < N; j++ {
				if beta == 0.0 {
					c[pc+j] = 0
				} else {
					c[pc+j] *= beta
				}
			}
		}
	}

	// If alpha is zero, we're done
	if alpha == 0.0 {
		return
	}

	upper := uplo == 'U' || uplo == 'u'
	unit := diag == 'U' || diag == 'u'
	transposed := trans == 'T' || trans == 't'

	// op returns element (r, k) of op(A); the caller keeps (r, k) inside the triangle of op(A), so nothing outside it is read.
	op := func(r, k int) float32 {
		if r == k && unit {
			return 1
		}
		if transposed {
			return a[k*ldA+r]
		}
		return a[r*ldA+k]
	}
	// opUpper: op(A) is an upper triangle (transposing swaps the triangles).
	opUpper := upper != transposed

	if side == 'L' || side == 'l' {
		// C[i][j] += alpha * sum_k op(A)[i][k] * B[k][j], k in the triangle row i
		for i := 0; i < M; i++ {
			k0, k1 := 0, i
			if opUpper {
				k0, k1 = i, M-1
			}
			for j := 0; j < N; j++ {
				sum := float32(0.0)
				if unit { // the unit diagonal's term first, then the triangle without it
					sum = b[i*ldB+j]
				}
				for k := k0; k <= k1; k++ {
					if unit && k == i {
						continue
					}
					sum += op(i, k) * b[k*ldB+j]
				}
				c[i*ldC+j] += alpha * sum
			}
		}
		return
	}

	// C[i][j] += alpha * sum_k B[i][k] * op(A)[k][j], k in the triangle column j
	for i := 0; i < M; i++ {
		for j := 0; j < N; j++ {
			k0, k1 := j, N-1
			if opUpper {
				k0, k1 = 0, j
			}
			sum := float32(0.0)
			if unit {
				sum = b[i*ldB+j]
			}
			for k := k0; k <= k1; k++ {
				if unit && k == j {
					continue
				}
				sum += b[i*ldB+k] * op(k, j)
			}
			c[i*ldC+j] += alpha * sum
		}
	}
}
