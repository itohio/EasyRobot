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
	if len(a) < M*ldA {
		return ErrBadDimensions
	}
	if len(u) < M*ldU {
		return ErrBadDimensions
	}
	if len(s) < N {
		return ErrBadDimensions
	}
	if len(vt) < N*ldVt {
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

	// Initialize output matrices
	// Vt will accumulate transformations
	for i := 0; i < N; i++ {
		for j := 0; j < N; j++ {
			setElem(vt, ldVt, i, j, 0.0)
		}
	}

	var flag bool
	var i, its, j, jj, k, l, nm int
	var anorm, c, f, g, h, sVal, scale, x, y, z float32

	// Householder reduction to bidiagonal form
	g = 0.0
	scale = 0.0
	anorm = 0.0
	for i = 0; i < N; i++ {
		l = i + 1
		rv1[i] = scale * g
		g = 0.0
		sVal = 0.0
		scale = 0.0

		if i < M {
			for k = i; k < M; k++ {
				scale += math32.Abs(getElem(work, N, k, i))
			}
			if scale != 0.0 {
				for k = i; k < M; k++ {
					val := getElem(work, N, k, i) / scale
					setElem(work, N, k, i, val)
					sVal += val * val
				}
				f = getElem(work, N, i, i)
				g = -sign(math32.Sqrt(sVal), f)
				h = f*g - sVal
				setElem(work, N, i, i, f-g)
				for j = l; j < N; j++ {
					sVal = 0.0
					for k = i; k < M; k++ {
						sVal += getElem(work, N, k, i) * getElem(work, N, k, j)
					}
					f = sVal / h
					for k = i; k < M; k++ {
						val := getElem(work, N, k, j) + f*getElem(work, N, k, i)
						setElem(work, N, k, j, val)
					}
				}
				for k = i; k < M; k++ {
					val := getElem(work, N, k, i) * scale
					setElem(work, N, k, i, val)
				}
			}
		}
		s[i] = scale * g
		g = 0.0
		sVal = 0.0
		scale = 0.0

		if i < M && i != (N-1) {
			for k = l; k < N; k++ {
				scale += math32.Abs(getElem(work, N, i, k))
			}
			if scale != 0.0 {
				for k = l; k < N; k++ {
					val := getElem(work, N, i, k) / scale
					setElem(work, N, i, k, val)
					sVal += val * val
				}
				f = getElem(work, N, i, l)
				g = -sign(math32.Sqrt(sVal), f)
				h = f*g - sVal
				setElem(work, N, i, l, f-g)
				for k = l; k < N; k++ {
					rv1[k] = getElem(work, N, i, k) / h
				}
				for j = l; j < M; j++ {
					sVal = 0.0
					for k = l; k < N; k++ {
						sVal += getElem(work, N, j, k) * getElem(work, N, i, k)
					}
					for k = l; k < N; k++ {
						val := getElem(work, N, j, k) + sVal*rv1[k]
						setElem(work, N, j, k, val)
					}
				}
				for k = l; k < N; k++ {
					val := getElem(work, N, i, k) * scale
					setElem(work, N, i, k, val)
				}
			}
		}
		anorm = fmax(anorm, math32.Abs(s[i])+math32.Abs(rv1[i]))
	}

	// Accumulation of right-hand transformation
	for i = N - 1; i >= 0; i-- {
		if i < (N - 1) {
			if g != 0.0 {
				for j = l; j < N; j++ {
					val := (getElem(work, N, i, j) / getElem(work, N, i, l)) / g
					setElem(vt, ldVt, j, i, val)
				}
				for j = l; j < N; j++ {
					sVal = 0.0
					for k = l; k < N; k++ {
						sVal += getElem(work, N, i, k) * getElem(vt, ldVt, k, j)
					}
					for k = l; k < N; k++ {
						val := getElem(vt, ldVt, k, j) + sVal*getElem(vt, ldVt, k, i)
						setElem(vt, ldVt, k, j, val)
					}
				}
			}
			for j = l; j < N; j++ {
				setElem(vt, ldVt, i, j, 0.0)
				setElem(vt, ldVt, j, i, 0.0)
			}
		}
		setElem(vt, ldVt, i, i, 1.0)
		g = rv1[i]
		l = i
	}

	// Accumulation of left-hand transformations
	// Apply transformations to U matrix - work matrix accumulates U
	minMN := imin(M, N)
	for i = minMN - 1; i >= 0; i-- {
		l = i + 1
		g = s[i]
		for j = l; j < N; j++ {
			setElem(work, N, i, j, 0.0)
		}
		if g != 0.0 {
			g = 1.0 / g
			for j = l; j < N; j++ {
				sVal = 0.0
				for k = l; k < M; k++ {
					sVal += getElem(work, N, k, i) * getElem(work, N, k, j)
				}
				f = (sVal / getElem(work, N, i, i)) * g
				for k = i; k < M; k++ {
					val := getElem(work, N, k, j) + f*getElem(work, N, k, i)
					setElem(work, N, k, j, val)
				}
			}
			for j = i; j < M; j++ {
				val := getElem(work, N, j, i) * g
				setElem(work, N, j, i, val)
			}
		} else {
			for j = i; j < M; j++ {
				setElem(work, N, j, i, 0.0)
			}
		}
		val := getElem(work, N, i, i) + 1.0
		setElem(work, N, i, i, val)
	}

	// Diagonalization of the bidiagonal form: Loop over singular values
	maxIterations := 30
	for k = N - 1; k >= 0; k-- {
		for its = 1; its <= maxIterations; its++ {
			flag = true
			for l = k; l >= 0; l-- {
				nm = l - 1
				if float32(math32.Abs(rv1[l])+anorm) == anorm {
					flag = false
					break
				}
				if nm >= 0 && float32(math32.Abs(s[nm])+anorm) == anorm {
					break
				}
			}
			if flag {
				c = 0.0
				sVal = 1.0
				for i = l; i <= k; i++ {
					f = sVal * rv1[i]
					rv1[i] = c * rv1[i]
					if float32(math32.Abs(f)+anorm) == anorm {
						break
					}
					g = s[i]
					h = pytag(f, g)
					s[i] = h
					h = 1.0 / h
					c = g * h
					sVal = -f * h
					for j = 0; j < M; j++ {
						y = getElem(work, N, j, nm)
						z = getElem(work, N, j, i)
						setElem(work, N, j, nm, y*c+z*sVal)
						setElem(work, N, j, i, z*c-y*sVal)
					}
				}
			}
			z = s[k]
			if l == k {
				// Convergence
				if z < 0.0 {
					// Singular value is made nonnegative
					s[k] = -z
					for j = 0; j < N; j++ {
						val := getElem(vt, ldVt, j, k)
						setElem(vt, ldVt, j, k, -val)
					}
				}
				break
			}
			if its == maxIterations {
				return ErrMaxIterations
			}
			x = s[l]
			nm = k - 1
			y = s[nm]
			g = rv1[nm]
			h = rv1[k]
			f = ((y-z)*(y+z) + (g-h)*(g+h)) / (2.0 * h * y)
			g = pytag(f, 1.0)
			f = ((x-z)*(x+z) + h*((y/(f+sign(g, f)))-h)) / x
			c = 1.0
			sVal = 1.0
			// Next QR transformation
			for j = l; j < nm+1; j++ {
				i = j + 1
				g = rv1[i]
				y = s[i]
				h = sVal * g
				g = c * g
				z = pytag(f, h)
				rv1[j] = z
				c = f / z
				sVal = h / z
				f = x*c + g*sVal
				g = g*c - x*sVal
				h = y * sVal
				y *= c
				for jj = 0; jj < N; jj++ {
					x = getElem(vt, ldVt, jj, j)
					z = getElem(vt, ldVt, jj, i)
					setElem(vt, ldVt, jj, j, x*c+z*sVal)
					setElem(vt, ldVt, jj, i, z*c-x*sVal)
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
				for jj = 0; jj < M; jj++ {
					y = getElem(work, N, jj, j)
					z = getElem(work, N, jj, i)
					setElem(work, N, jj, j, y*c+z*sVal)
					setElem(work, N, jj, i, z*c-y*sVal)
				}
			}
			rv1[l] = 0.0
			rv1[k] = f
			s[k] = x
		}
	}

	// Copy accumulated U from work to output u (work is M x N, but U is M x M)
	for i = 0; i < M; i++ {
		for j = 0; j < N && j < M; j++ {
			setElem(u, ldU, i, j, getElem(work, N, i, j))
		}
		// For M > N, compute remaining columns to complete orthonormal basis
		// Use Gram-Schmidt on standard basis vectors
		for j = N; j < M; j++ {
			// Start with standard basis vector e_j = [0,0,...,1,...,0] at position j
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
				for l = 0; l < M; l++ {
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
	}

	return nil
}
