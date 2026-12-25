// Non-negative least squares.

package fp32

import (
	"github.com/chewxy/math32"
)

// Gnnls is GNNLS: it solves non-negative least squares min ||AX - B|| subject to X >= 0
// Input: a contains M × N matrix (row-major, ldA ≥ N)
//
//	b contains M × 1 right-hand side vector (modified in-place)
//
// Output: x contains N × 1 solution vector (non-negative)
// Returns: residual norm ||AX - B||
// Algorithm: Lawson-Hanson active set method with Householder QR decomposition
// Reference: C. L. Lawson and R. J. Hanson, 'Solving Least Squares Problems'
func Gnnls(x, a, b []float32, ldA, M, N int) (rNorm float32, err error) {
	if M <= 0 || N <= 0 {
		return 0, ErrBadDimensions
	}
	if len(a) < M*ldA {
		return 0, ErrBadDimensions
	}
	if len(b) < M {
		return 0, ErrBadDimensions
	}
	if len(x) < N {
		return 0, ErrBadDimensions
	}
	// The Householder helpers take the row count as len(a)/ldA: show them exactly the M rows, not what follows in a larger buffer.
	a = a[:M*ldA]

	const (
		zero   = float32(0.0)
		two    = float32(2.0)
		factor = float32(0.0001)
	)

	// Working vectors
	zz := Pool.Get(M)
	defer Pool.Put(zz)
	w := Pool.Get(N)
	defer Pool.Put(w)
	index := make([]int, N)

	// Initialize solution vector
	for i := 0; i < N; i++ {
		x[i] = zero
		index[i] = i
	}

	// Set Z indices
	iz2 := N - 1
	iz1 := 0
	nsetp := -1
	npp1 := 0

	itmax := 3 * N
	iter := 0

	// Main Loop
	for {
		if iz1 > iz2 || nsetp >= M-1 {
			goto terminate // Quit if all coefficients are already in solution
		}

		// Compute Components of the Dual (Negative Gradient) Vector W
		for iz := iz1; iz <= iz2; iz++ {
			j := index[iz]
			var sm float32 = zero
			for l := npp1; l < M; l++ {
				sm += getElem(a, ldA, l, j) * b[l]
			}
			w[j] = sm
		}

		// Find Largest Positive W[j]
		var wmax float32
		var izmax int
		var j int
		var up float32
		var found bool

		for {
			wmax = zero
			izmax = -1
			for iz := iz1; iz <= iz2; iz++ {
				jTest := index[iz]
				if w[jTest] > wmax {
					wmax = w[jTest]
					izmax = iz
				}
			}

			if wmax <= zero {
				goto terminate // Quit - Kuhn-Tucker Conditions Are Satisfied
			}

			iz := izmax
			j = index[iz]

			// The Sign of W[j] is OK for j to Be Moved to Set P.
			// Begin the Transformation and Check New Diagonal Element to Avoid
			// Near Linear Dependence

			asave := getElem(a, ldA, npp1, j)

			up, err = H1(a, j, npp1, npp1+1, ldA, DefaultRange)
			if err != nil {
				return 0, err
			}
			if npp1+1 >= M {
				// The pivot is the last row: there is nothing below it to reflect, H1 leaves the column as it is and returns 0, which
				// would read as a column of zeros. The column is zero only if the pivot element is.
				up = asave
			}
			if up == zero {
				w[j] = zero
				found = false
				continue
			}

			var unorm float32 = zero
			for l := 0; l <= nsetp; l++ {
				val := getElem(a, ldA, l, j)
				unorm += val * val
			}
			unorm = math32.Sqrt(unorm)

			if (unorm + math32.Abs(getElem(a, ldA, npp1, j))*factor) > unorm {
				// Col j is Sufficiently Independent
				// Copy B into ZZ, update ZZ
				// Solve for Ztest ( = Proposed New Value for X[j] )

				for l := 0; l < M; l++ {
					zz[l] = b[l]
				}
				if err := H2(a, zz, j, npp1, npp1+1, up, ldA, DefaultRange); err != nil {
					return 0, err
				}

				// See if ztest is Positive
				// Reject j as a Candidate to be Moved from Set Z to Set P
				// Restore A(npp1,j), Set W(j)=0., and Loop Back to Test Dual

				if getElem(a, ldA, npp1, j) == zero {
					setElem(a, ldA, npp1, j, asave)
					w[j] = zero
					continue
				}

				ztest := zz[npp1] / getElem(a, ldA, npp1, j)
				if ztest > zero {
					found = true
					break
				}
			}

			if found {
				break
			}

			// Coeffs Again
			setElem(a, ldA, npp1, j, asave)
			w[j] = zero
		}

		// The Index j=index(iz) has been Selected to be Moved from
		// Set Z to Set P. Update B, Update Indices, Apply Householder
		// Transformation to Cols in New Set Z, Zero Subdiagonal ELTS
		// in Col j, Set W(j)=0.

		for l := 0; l < M; l++ {
			b[l] = zz[l]
		}

		index[izmax] = index[iz1]
		index[iz1] = j
		jSelected := j
		upSelected := up
		iz1++
		nsetp = npp1
		npp1++

		if iz1 <= iz2 {
			for jz := iz1; jz <= iz2; jz++ {
				jj := index[jz]
				if err := H3(a, jSelected, nsetp, npp1, upSelected, jj, ldA, DefaultRange); err != nil {
					return 0, err
				}
			}
		}

		if nsetp != M-1 {
			for l := npp1; l < M; l++ {
				setElem(a, ldA, l, jSelected, zero)
			}
		}
		w[jSelected] = zero

		// Solve Triangular System
		// Store Temporal Solution in ZZ

		for l := 0; l <= nsetp; l++ {
			ip := nsetp - l
			if l != 0 {
				jj := index[ip+1]
				for ii := 0; ii <= ip; ii++ {
					zz[ii] -= getElem(a, ldA, ii, jj) * zz[ip+1]
				}
			}
			jj := index[ip]
			ajj := getElem(a, ldA, ip, jj)
			if ajj == zero {
				return 0, ErrSingularMatrix
			}
			zz[ip] /= ajj
		}

		// Secondary Loop
		for {
			iter++ // Iteration Counter
			if iter > itmax {
				return 0, ErrMaxIterations
			}

			// See if all new Constrained Coeffs are Feasible
			var alpha float32 = two
			var jj int
			for ip := 0; ip <= nsetp; ip++ {
				l := index[ip]
				if zz[ip] <= zero {
					var t float32 = -x[l] / (zz[ip] - x[l])
					if alpha > t {
						alpha = t
						jj = ip
					}
				}
			}

			// If all new constrained Coeffs are Feasible then alpha will
			// still = 2. If so exit from Secondary Loop

			if alpha == two {
				break // Exit from Secondary Loop
			}

			// Otherwise use alpha which will be between 0. and 1. To
			// Interpolate between the old X and new ZZ.

			for ip := 0; ip <= nsetp; ip++ {
				l := index[ip]
				x[l] += alpha * (zz[ip] - x[l])
			}

			// Modify A and B and the Index Arrays to Move Coefficient i
			// from Set P to Set Z

			i := index[jj]

			for {
				x[i] = zero

				if jj != nsetp {
					jj++
					for jCol := jj; jCol <= nsetp; jCol++ {
						ii := index[jCol]
						index[jCol-1] = ii
						cc, ss, sig := G1(getElem(a, ldA, jCol-1, ii), getElem(a, ldA, jCol, ii))
						setElem(a, ldA, jCol-1, ii, sig)
						setElem(a, ldA, jCol, ii, zero)
						for l := 0; l < N; l++ {
							if l != ii {
								var xVal, yVal float32
								xVal = getElem(a, ldA, jCol-1, l)
								yVal = getElem(a, ldA, jCol, l)
								G2(cc, ss, &xVal, &yVal)
								setElem(a, ldA, jCol-1, l, xVal)
								setElem(a, ldA, jCol, l, yVal)
							}
						}
						var xVal, yVal float32
						xVal = b[jCol-1]
						yVal = b[jCol]
						G2(cc, ss, &xVal, &yVal)
						b[jCol-1] = xVal
						b[jCol] = yVal
					}
				}

				npp1 = nsetp
				nsetp--
				iz1--
				index[iz1] = i

				// See if the Remaining Coeffs in Set P are Feasible. They should
				// be because of the Way alpha was Determined.
				// If any are infeasible it is Due to Round-off Error. Any
				// that are Nonpositive will be set to zero
				// and Moved from Set P to Set Z.

				found = false
				for jj := 0; jj <= nsetp; jj++ {
					i = index[jj]
					if x[i] <= zero {
						found = true
						break
					}
				}
				if !found {
					break
				}
			}

			// Copy B into ZZ. Then Solve again and Loop Back.

			for i := 0; i < M; i++ {
				zz[i] = b[i]
			}

			for l := 0; l <= nsetp; l++ {
				ip := nsetp - l
				if l != 0 {
					jj := index[ip+1]
					for ii := 0; ii <= ip; ii++ {
						zz[ii] -= getElem(a, ldA, ii, jj) * zz[ip+1]
					}
				}
				jj := index[ip]
				ajj := getElem(a, ldA, ip, jj)
				if ajj == zero {
					return 0, ErrSingularMatrix
				}
				zz[ip] /= ajj
			}
		}

		// End of Secondary Loop

		for ip := 0; ip <= nsetp; ip++ {
			i := index[ip]
			x[i] = zz[ip]
		}
	} // All New Coeffs are Positive. Loop Back to Beginning

	// End of Main Loop

terminate:
	// Compute the norm of the Final Residual Vector
	var sm float32 = zero

	if npp1 >= M {
		for j := 0; j < N; j++ {
			w[j] = zero
		}
	} else {
		for i := npp1; i < M; i++ {
			sm += b[i] * b[i]
		}
	}

	rNorm = math32.Sqrt(sm)
	return rNorm, nil
}
