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
	if M <= 0 || N <= 0 || len(a) < M*ldA || len(b) < M || len(x) < N {
		return 0, ErrBadDimensions
	}
	// The Householder helpers take the row count as len(a)/ldA: show them exactly the M rows, not what follows in a larger buffer.
	a = a[:M*ldA]

	zz := Pool.Get(M)
	defer Pool.Put(zz)
	w := Pool.Get(N)
	defer Pool.Put(w)
	st := nnlsState{
		a: a, b: b, x: x, w: w, zz: zz,
		index: make([]int, N),
		ldA:   ldA, m: M, n: N,
		iz2: N - 1, nsetp: -1, itmax: 3 * N,
	}
	for i := 0; i < N; i++ {
		x[i] = 0
		st.index[i] = i
	}

	for st.iz1 <= st.iz2 && st.nsetp < M-1 {
		st.dual()
		j, up, izmax, ok, err := st.pickColumn()
		if err != nil {
			return 0, err
		}
		if !ok {
			break // Kuhn-Tucker conditions are satisfied
		}
		if err := st.moveToSetP(j, up, izmax); err != nil {
			return 0, err
		}
		if err := st.solveTriangular(); err != nil {
			return 0, err
		}
		if err := st.secondaryLoop(); err != nil {
			return 0, err
		}
		for ip := 0; ip <= st.nsetp; ip++ {
			x[st.index[ip]] = zz[ip]
		}
	}

	return st.residualNorm(), nil
}

// nnlsState is the Lawson-Hanson working set of Gnnls: columns index[0..iz1) are the
// passive set P (the positive coefficients), index[iz1..iz2] the active set Z.
type nnlsState struct {
	a, b, x, w, zz []float32
	index          []int
	ldA, m, n      int
	iz1, iz2       int
	nsetp, npp1    int // nsetp = |P|-1, npp1 = |P|
	iter, itmax    int
}

// residualNorm is the norm of the final residual vector: the part of B below the passive set.
func (st *nnlsState) residualNorm() float32 {
	var sm float32
	if st.npp1 >= st.m {
		for j := 0; j < st.n; j++ {
			st.w[j] = 0
		}
	} else {
		for i := st.npp1; i < st.m; i++ {
			sm += st.b[i] * st.b[i]
		}
	}
	return math32.Sqrt(sm)
}

// dual computes the dual (negative gradient) vector W for the columns in Z.
func (st *nnlsState) dual() {
	for iz := st.iz1; iz <= st.iz2; iz++ {
		j := st.index[iz]
		var sm float32
		for l := st.npp1; l < st.m; l++ {
			sm += getElem(st.a, st.ldA, l, j) * st.b[l]
		}
		st.w[j] = sm
	}
}

// pickColumn finds the column of Z with the largest positive W whose Householder
// transformation keeps it independent of P and gives a positive new coefficient. It returns
// the column j, its Householder scalar up and its position izmax in index. ok is false when
// no column qualifies (the Kuhn-Tucker conditions hold). On success ZZ holds the transformed B.
func (st *nnlsState) pickColumn() (j int, up float32, izmax int, ok bool, err error) {
	a, ldA, npp1 := st.a, st.ldA, st.npp1
	for {
		var wmax float32
		izmax = -1
		for iz := st.iz1; iz <= st.iz2; iz++ {
			if jTest := st.index[iz]; st.w[jTest] > wmax {
				wmax = st.w[jTest]
				izmax = iz
			}
		}
		if wmax <= 0 {
			return 0, 0, 0, false, nil
		}
		j = st.index[izmax]

		// The sign of W[j] is OK for j to be moved to set P. Begin the transformation and check
		// the new diagonal element to avoid near linear dependence.
		asave := getElem(a, ldA, npp1, j)
		up, err = H1(a, j, npp1, npp1+1, ldA, DefaultRange)
		if err != nil {
			return 0, 0, 0, false, err
		}
		if npp1+1 >= st.m {
			// The pivot is the last row: there is nothing below it to reflect, H1 leaves the column as it is and returns 0, which
			// would read as a column of zeros. The column is zero only if the pivot element is.
			up = asave
		}
		if up == 0 {
			st.w[j] = 0
			continue
		}

		ok, err = st.accept(j, up)
		if err != nil {
			return 0, 0, 0, false, err
		}
		if ok {
			return j, up, izmax, true, nil
		}
		// Reject j as a candidate: restore A(npp1,j), set W(j)=0 and test the dual again.
		setElem(a, ldA, npp1, j, asave)
		st.w[j] = 0
	}
}

// accept reports whether column j, whose Householder scalar is up, is sufficiently independent of
// P and gives a positive new coefficient. If so ZZ holds B updated by the transformation.
func (st *nnlsState) accept(j int, up float32) (bool, error) {
	const factor = float32(0.0001)
	a, ldA, npp1 := st.a, st.ldA, st.npp1
	var unorm float32
	for l := 0; l <= st.nsetp; l++ {
		val := getElem(a, ldA, l, j)
		unorm += val * val
	}
	unorm = math32.Sqrt(unorm)
	if unorm+math32.Abs(getElem(a, ldA, npp1, j))*factor <= unorm {
		return false, nil
	}
	// Copy B into ZZ, update ZZ and solve for ztest, the proposed new value of X[j].
	copy(st.zz[:st.m], st.b[:st.m])
	if err := H2(a, st.zz, j, npp1, npp1+1, up, ldA, DefaultRange); err != nil {
		return false, err
	}
	if getElem(a, ldA, npp1, j) == 0 {
		return false, nil
	}
	return st.zz[npp1]/getElem(a, ldA, npp1, j) > 0, nil
}

// moveToSetP moves column j from Z to P: it updates B and the index, applies the Householder
// transformation to the columns left in Z and zeroes the subdiagonal of column j.
func (st *nnlsState) moveToSetP(j int, up float32, izmax int) error {
	copy(st.b[:st.m], st.zz[:st.m])
	st.index[izmax] = st.index[st.iz1]
	st.index[st.iz1] = j
	st.iz1++
	st.nsetp = st.npp1
	st.npp1++

	for jz := st.iz1; jz <= st.iz2; jz++ {
		if err := H3(st.a, j, st.nsetp, st.npp1, up, st.index[jz], st.ldA, DefaultRange); err != nil {
			return err
		}
	}
	if st.nsetp != st.m-1 {
		for l := st.npp1; l < st.m; l++ {
			setElem(st.a, st.ldA, l, j, 0)
		}
	}
	st.w[j] = 0
	return nil
}

// solveTriangular solves the triangular system of P by back substitution and leaves the
// temporary solution in ZZ.
func (st *nnlsState) solveTriangular() error {
	for l := 0; l <= st.nsetp; l++ {
		ip := st.nsetp - l
		if l != 0 {
			jj := st.index[ip+1]
			for ii := 0; ii <= ip; ii++ {
				st.zz[ii] -= getElem(st.a, st.ldA, ii, jj) * st.zz[ip+1]
			}
		}
		ajj := getElem(st.a, st.ldA, ip, st.index[ip])
		if ajj == 0 {
			return ErrSingularMatrix
		}
		st.zz[ip] /= ajj
	}
	return nil
}

// secondaryLoop interpolates between the old X and the new ZZ until every constrained
// coefficient is feasible, moving the ones that hit zero from P back to Z.
func (st *nnlsState) secondaryLoop() error {
	const two = float32(2.0)
	for {
		st.iter++
		if st.iter > st.itmax {
			return ErrMaxIterations
		}

		// See if all new constrained coefficients are feasible: alpha stays 2 if so.
		alpha := two
		var jj int
		for ip := 0; ip <= st.nsetp; ip++ {
			l := st.index[ip]
			if st.zz[ip] <= 0 {
				if t := -st.x[l] / (st.zz[ip] - st.x[l]); alpha > t {
					alpha = t
					jj = ip
				}
			}
		}
		if alpha == two {
			return nil
		}

		// Otherwise alpha is between 0 and 1: interpolate between the old X and the new ZZ.
		for ip := 0; ip <= st.nsetp; ip++ {
			l := st.index[ip]
			st.x[l] += alpha * (st.zz[ip] - st.x[l])
		}
		st.dropNonPositive(jj)

		// Copy B into ZZ, then solve again and loop back.
		copy(st.zz[:st.m], st.b[:st.m])
		if err := st.solveTriangular(); err != nil {
			return err
		}
	}
}

// dropNonPositive moves the coefficient at position jj of P to Z, and then every coefficient
// of P that is not positive (they are infeasible only through round-off).
func (st *nnlsState) dropNonPositive(jj int) {
	i := st.index[jj]
	for {
		st.x[i] = 0
		if jj != st.nsetp {
			jj++
			st.rotateOut(jj)
		}
		st.npp1 = st.nsetp
		st.nsetp--
		st.iz1--
		st.index[st.iz1] = i

		found := false
		for jj := 0; jj <= st.nsetp; jj++ {
			i = st.index[jj]
			if st.x[i] <= 0 {
				found = true
				break
			}
		}
		if !found {
			return
		}
	}
}

// rotateOut shifts the columns jj..nsetp of P down by one place, restoring the triangular
// form with a Givens rotation per column and applying it to the other columns and to B.
func (st *nnlsState) rotateOut(jj int) {
	a, ldA := st.a, st.ldA
	for jCol := jj; jCol <= st.nsetp; jCol++ {
		ii := st.index[jCol]
		st.index[jCol-1] = ii
		cc, ss, sig := G1(getElem(a, ldA, jCol-1, ii), getElem(a, ldA, jCol, ii))
		setElem(a, ldA, jCol-1, ii, sig)
		setElem(a, ldA, jCol, ii, 0)
		for l := 0; l < st.n; l++ {
			if l != ii {
				xVal := getElem(a, ldA, jCol-1, l)
				yVal := getElem(a, ldA, jCol, l)
				G2(cc, ss, &xVal, &yVal)
				setElem(a, ldA, jCol-1, l, xVal)
				setElem(a, ldA, jCol, l, yVal)
			}
		}
		xVal, yVal := st.b[jCol-1], st.b[jCol]
		G2(cc, ss, &xVal, &yVal)
		st.b[jCol-1], st.b[jCol] = xVal, yVal
	}
}
