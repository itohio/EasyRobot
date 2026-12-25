package fp32

import (
	"math"
	"math/rand"
	"testing"
)

// LAPACK-like routines are checked by what they promise, in float64: the factors multiply back to A, orthogonal factors are orthonormal,
// the pseudo-inverse satisfies the Penrose conditions, NNLS is compared with an exhaustive search over the passive sets.

func randMat(r *rand.Rand, m, n, ld int) []float32 {
	a := make([]float32, m*ld+1)
	for i := range a {
		a[i] = float32(r.NormFloat64())
	}
	return a
}

func mul64(a [][]float64, b [][]float64) [][]float64 {
	m, k, n := len(a), len(b), len(b[0])
	c := make([][]float64, m)
	for i := range c {
		c[i] = make([]float64, n)
		for j := 0; j < n; j++ {
			for p := 0; p < k; p++ {
				c[i][j] += a[i][p] * b[p][j]
			}
		}
	}
	return c
}

func to64(a []float32, m, n, ld int) [][]float64 {
	out := make([][]float64, m)
	for i := range out {
		out[i] = make([]float64, n)
		for j := range out[i] {
			out[i][j] = float64(a[i*ld+j])
		}
	}
	return out
}

func maxDiff(a, b [][]float64) float64 {
	d := 0.0
	for i := range a {
		for j := range a[i] {
			d = math.Max(d, math.Abs(a[i][j]-b[i][j]))
		}
	}
	return d
}

func transpose64(a [][]float64) [][]float64 {
	out := make([][]float64, len(a[0]))
	for j := range out {
		out[j] = make([]float64, len(a))
		for i := range a {
			out[j][i] = a[i][j]
		}
	}
	return out
}

func identity64(n int) [][]float64 {
	out := make([][]float64, n)
	for i := range out {
		out[i] = make([]float64, n)
		out[i][i] = 1
	}
	return out
}

func TestGeqrfOrgqrReconstruct(t *testing.T) {
	r := rand.New(rand.NewSource(21))
	for it := 0; it < 200; it++ {
		M, N := 1+r.Intn(6), 1+r.Intn(6)
		ldA, ldQ := N+r.Intn(2), M+r.Intn(2)
		a := randMat(r, M, N, ldA)
		a0 := to64(a, M, N, ldA)
		K := min(M, N)
		tau := make([]float32, K)
		if err := Geqrf(a, tau, ldA, M, N); err != nil {
			t.Fatalf("Geqrf %dx%d: %v", M, N, err)
		}
		q := make([]float32, M*ldQ+1)
		if err := Orgqr(q, a, tau, ldA, ldQ, M, N, K); err != nil {
			t.Fatalf("Orgqr %dx%d: %v", M, N, err)
		}
		Q := to64(q, M, M, ldQ)
		R := make([][]float64, M)
		for i := range R {
			R[i] = make([]float64, N)
			for j := i; j < N; j++ {
				R[i][j] = float64(a[i*ldA+j])
			}
		}
		if d := maxDiff(mul64(transpose64(Q), Q), identity64(M)); d > 2e-4 {
			t.Fatalf("%dx%d: Q is not orthonormal, max |QtQ - I| = %g", M, N, d)
		}
		if d := maxDiff(mul64(Q, R), a0); d > 2e-4 {
			t.Fatalf("%dx%d: Q*R differs from A by %g", M, N, d)
		}
	}
}

func TestGetrfFactorsMultiplyBack(t *testing.T) {
	r := rand.New(rand.NewSource(22))
	for it := 0; it < 200; it++ {
		M, N := 1+r.Intn(6), 1+r.Intn(6)
		ldA, ldL, ldU := N+r.Intn(2), min(M, N)+r.Intn(2), N+r.Intn(2)
		a := randMat(r, M, N, ldA)
		a0 := to64(a, M, N, ldA)
		K := min(M, N)
		// the row exchanges applied in order to A give L*U
		pa := make([][]float64, M)
		copy(pa, a0)
		l, u, ip := make([]float32, M*ldL+1), make([]float32, K*ldU+1), make([]int, K)
		work := append([]float32(nil), a...)
		if err := Getrf_IP(work, ip, ldA, M, N); err != nil {
			t.Fatalf("Getrf_IP %dx%d: %v", M, N, err)
		}
		L, U := make([][]float64, M), make([][]float64, K)
		for i := range L {
			L[i] = make([]float64, K)
			for j := 0; j < K; j++ {
				switch {
				case j < i:
					L[i][j] = float64(work[i*ldA+j])
				case j == i:
					L[i][j] = 1
				}
			}
		}
		for i := range U {
			U[i] = make([]float64, N)
			for j := i; j < N; j++ {
				U[i][j] = float64(work[i*ldA+j])
			}
		}
		for i := 0; i < K; i++ {
			if ip[i] < 0 || ip[i] >= M {
				t.Fatalf("Getrf_IP %dx%d: pivot %d = %d out of range", M, N, i, ip[i])
			}
			pa[i], pa[ip[i]] = pa[ip[i]], pa[i]
		}
		if d := maxDiff(mul64(L, U), pa); d > 2e-4 {
			t.Fatalf("Getrf_IP %dx%d: L*U differs from P*A by %g", M, N, d)
		}
		if err := Getrf(a, l, u, ip, ldA, ldL, ldU, M, N); err != nil {
			t.Fatalf("Getrf %dx%d: %v", M, N, err)
		}
		L2, U2 := to64(l, M, K, ldL), to64(u, K, N, ldU)
		pa2 := make([][]float64, M)
		copy(pa2, a0)
		for i := 0; i < K; i++ {
			pa2[i], pa2[ip[i]] = pa2[ip[i]], pa2[i]
		}
		if d := maxDiff(mul64(L2, U2), pa2); d > 2e-4 {
			t.Fatalf("Getrf %dx%d: L*U differs from P*A by %g", M, N, d)
		}
	}
}

func TestGetriInverts(t *testing.T) {
	r := rand.New(rand.NewSource(23))
	for it := 0; it < 200; it++ {
		N := 1 + r.Intn(7)
		ld, ldInv := N, N // Getri takes ldA = ldInv = N only
		a := randMat(r, N, N, ld)
		for i := 0; i < N; i++ {
			a[i*ld+i] += 4 // well conditioned
		}
		a0 := to64(a, N, N, ld)
		lu, ip, inv := append([]float32(nil), a...), make([]int, N), make([]float32, N*ldInv+1)
		if err := Getrf_IP(lu, ip, ld, N, N); err != nil {
			t.Fatal(err)
		}
		if err := Getri(inv, lu, ld, ldInv, N, ip); err != nil {
			t.Fatal(err)
		}
		if d := maxDiff(mul64(a0, to64(inv, N, N, ldInv)), identity64(N)); d > 2e-4 {
			t.Fatalf("N=%d: A*inv(A) differs from I by %g", N, d)
		}
	}
}

func TestGesvdReconstructs(t *testing.T) {
	r := rand.New(rand.NewSource(24))
	for it := 0; it < 150; it++ {
		N := 1 + r.Intn(5)
		M := N + r.Intn(4)
		ldA, ldU, ldVt := N+r.Intn(2), M+r.Intn(2), N+r.Intn(2)
		a := randMat(r, M, N, ldA)
		a0 := to64(a, M, N, ldA)
		u, s, vt := make([]float32, M*ldU+1), make([]float32, N+1), make([]float32, N*ldVt+1)
		if err := Gesvd(u, s, vt, a, ldA, ldU, ldVt, M, N); err != nil {
			t.Fatalf("Gesvd %dx%d: %v", M, N, err)
		}
		U, V := to64(u, M, M, ldU), to64(vt, N, N, ldVt) // vt holds V itself, per the doc
		for i := 0; i < N; i++ {
			if s[i] < 0 {
				t.Fatalf("Gesvd %dx%d: negative singular value: %v", M, N, s[:N])
			}
		}
		S := make([][]float64, M)
		for i := range S {
			S[i] = make([]float64, N)
			if i < N {
				S[i][i] = float64(s[i])
			}
		}
		if d := maxDiff(mul64(mul64(U, S), transpose64(V)), a0); d > 5e-4 {
			t.Fatalf("Gesvd %dx%d: U*S*V^T differs from A by %g", M, N, d)
		}
		if d := maxDiff(mul64(transpose64(V), V), identity64(N)); d > 5e-4 {
			t.Fatalf("Gesvd %dx%d: V is not orthonormal (%g)", M, N, d)
		}
		Un := make([][]float64, M)
		for i := range Un {
			Un[i] = U[i][:N]
		}
		if d := maxDiff(mul64(transpose64(Un), Un), identity64(N)); d > 5e-4 {
			t.Fatalf("Gesvd %dx%d: the first N columns of U are not orthonormal (%g)", M, N, d)
		}
	}
}

// The Moore-Penrose conditions: A*P*A = A and P*A*P = P (P the pseudo-inverse), for full-rank matrices of either shape.
func TestGepseuPenroseConditions(t *testing.T) {
	r := rand.New(rand.NewSource(25))
	for it := 0; it < 150; it++ {
		N := 1 + r.Intn(5)
		M := N + r.Intn(3) // Gepseu runs Gesvd, which needs M >= N
		ldA, ldP := N+r.Intn(2), M+r.Intn(2)
		a := randMat(r, M, N, ldA)
		a0 := to64(a, M, N, ldA)
		p := make([]float32, N*ldP+1)
		if err := Gepseu(p, a, ldA, ldP, M, N); err != nil {
			t.Fatalf("Gepseu %dx%d: %v", M, N, err)
		}
		P := to64(p, N, M, ldP)
		if d := maxDiff(mul64(mul64(a0, P), a0), a0); d > 2e-3 {
			t.Fatalf("Gepseu %dx%d: A*P*A differs from A by %g", M, N, d)
		}
		if d := maxDiff(mul64(mul64(P, a0), P), P); d > 2e-3 {
			t.Fatalf("Gepseu %dx%d: P*A*P differs from P by %g", M, N, d)
		}
	}
}

// solveLS64 solves min ||A[:,cols] z - b|| through the normal equations in float64 (small, well-conditioned problems).
func solveLS64(a [][]float64, b []float64, cols []int) []float64 {
	n := len(cols)
	g := make([][]float64, n)
	rhs := make([]float64, n)
	for i := range g {
		g[i] = make([]float64, n+1)
		for j := range g[i] {
			if j < n {
				for k := range a {
					g[i][j] += a[k][cols[i]] * a[k][cols[j]]
				}
			}
		}
		for k := range a {
			rhs[i] += a[k][cols[i]] * b[k]
		}
		g[i][n] = rhs[i]
	}
	for c := 0; c < n; c++ {
		p := c
		for i := c + 1; i < n; i++ {
			if math.Abs(g[i][c]) > math.Abs(g[p][c]) {
				p = i
			}
		}
		g[c], g[p] = g[p], g[c]
		if math.Abs(g[c][c]) < 1e-12 {
			return nil
		}
		for i := c + 1; i < n; i++ {
			f := g[i][c] / g[c][c]
			for j := c; j <= n; j++ {
				g[i][j] -= f * g[c][j]
			}
		}
	}
	z := make([]float64, n)
	for i := n - 1; i >= 0; i-- {
		z[i] = g[i][n]
		for j := i + 1; j < n; j++ {
			z[i] -= g[i][j] * z[j]
		}
		z[i] /= g[i][i]
	}
	return z
}

func TestGnnlsMatchesExhaustiveSearch(t *testing.T) {
	r := rand.New(rand.NewSource(26))
	for it := 0; it < 200; it++ {
		N := 1 + r.Intn(4)
		M := N + r.Intn(4)
		ldA := N + r.Intn(2)
		a := randMat(r, M, N, ldA)[:M*ldA] // a holds exactly M rows: Gnnls's Householder helpers read M as len(a)/ldA
		b := make([]float32, M)
		for i := range b {
			b[i] = float32(r.NormFloat64())
		}
		A, B := to64(a, M, N, ldA), make([]float64, M)
		for i := range B {
			B[i] = float64(b[i])
		}
		best, bestR := make([]float64, N), math.Inf(1)
		for mask := 0; mask < 1<<N; mask++ {
			var cols []int
			for j := 0; j < N; j++ {
				if mask>>j&1 == 1 {
					cols = append(cols, j)
				}
			}
			x := make([]float64, N)
			if len(cols) > 0 {
				z := solveLS64(A, B, cols)
				if z == nil {
					continue
				}
				ok := true
				for k, c := range cols {
					if z[k] < 0 {
						ok = false
					}
					x[c] = z[k]
				}
				if !ok {
					continue
				}
			}
			res := 0.0
			for i := 0; i < M; i++ {
				d := -B[i]
				for j := 0; j < N; j++ {
					d += A[i][j] * x[j]
				}
				res += d * d
			}
			if res < bestR {
				bestR, best = res, x
			}
		}
		x := make([]float32, N+1)
		bw := append([]float32(nil), b...)
		rn, err := Gnnls(x, a, bw, ldA, M, N)
		if err != nil {
			t.Fatalf("Gnnls %dx%d: %v", M, N, err)
		}
		for j := 0; j < N; j++ {
			if x[j] < 0 {
				t.Fatalf("Gnnls %dx%d: x[%d] = %v is negative", M, N, j, x[j])
			}
			if math.Abs(float64(x[j])-best[j]) > 2e-3*(1+math.Abs(best[j])) {
				t.Fatalf("Gnnls %dx%d: x = %v, exhaustive search gives %v", M, N, x[:N], best)
			}
		}
		if math.Abs(float64(rn)-math.Sqrt(bestR)) > 2e-3*(1+math.Sqrt(bestR)) {
			t.Fatalf("Gnnls %dx%d: residual norm %v, exhaustive search %v", M, N, rn, math.Sqrt(bestR))
		}
	}
}

// Gnnls is given M, but the Householder helpers it calls take the row count as len(a)/ldA, so an a that is a window onto a larger
// buffer (more rows after row M) gave a wrong answer or an error. The result must not depend on what follows row M.
func TestGnnlsIgnoresRowsBeyondM(t *testing.T) {
	r := rand.New(rand.NewSource(27))
	for it := 0; it < 100; it++ {
		N := 1 + r.Intn(3)
		M := N + 1 + r.Intn(3)
		ldA := N + r.Intn(2)
		a := randMat(r, M, N, ldA)[:M*ldA]
		b := make([]float32, M)
		for i := range b {
			b[i] = float32(r.NormFloat64())
		}
		xs, xl := make([]float32, N), make([]float32, N)
		rs, err := Gnnls(xs, append([]float32(nil), a...), append([]float32(nil), b...), ldA, M, N)
		if err != nil {
			t.Fatal(err)
		}
		big := append(append([]float32(nil), a...), fill(r, 3*ldA)...) // three more rows of unrelated data after row M
		rl, err := Gnnls(xl, big, append([]float32(nil), b...), ldA, M, N)
		if err != nil {
			t.Fatalf("Gnnls %dx%d with rows after M: %v", M, N, err)
		}
		if rl != rs {
			t.Fatalf("Gnnls %dx%d: residual %v with rows after M, %v without", M, N, rl, rs)
		}
		for j := range xs {
			if xs[j] != xl[j] {
				t.Fatalf("Gnnls %dx%d: x %v with rows after M, %v without", M, N, xl, xs)
			}
		}
	}
}
