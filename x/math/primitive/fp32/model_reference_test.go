package fp32

import (
	"fmt"
	"math"
	"math/rand"
	"testing"
)

// The references are written in float64, from the definitions (loops over the formula with leading dimensions and strides), and the float32
// result is accepted within a rounding bound scaled by the magnitude of the terms: tol * (|alpha|*sum|terms| + |beta*c|).

const modelTol = 4e-6

func rnd(r *rand.Rand) float32 { return float32(r.Intn(41)-20) / 8 } // multiples of 1/8 in [-2.5, 2.5]: exactly representable

func fill(r *rand.Rand, n int) []float32 {
	s := make([]float32, n)
	for i := range s {
		s[i] = rnd(r)
	}
	return s
}

func near(got float32, want, bound float64) bool {
	return math.Abs(float64(got)-want) <= modelTol*(bound+1)
}

// betaBound is the magnitude of beta*c in the error bound; with beta = 0 the old c is not read, whatever it holds (NaN included).
func betaBound(beta, c float32) float64 {
	if beta == 0 {
		return 0
	}
	return math.Abs(float64(beta) * float64(c))
}

var coefs = []float32{0, 1, -1, 0.5, -1.5, 2}

// --- level 1, strides 1..3 --------------------------------------------------------------------------------------------------

func TestLevel1AgainstFloat64(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for it := 0; it < 400; it++ {
		n := r.Intn(9)
		sx, sy := 1+r.Intn(3), 1+r.Intn(3)
		size := func(s int) int { return n*s + 1 }
		x, y := fill(r, size(sx)), fill(r, size(sy))
		alpha := coefs[r.Intn(len(coefs))]

		// Dot, Asum, Nrm2, Iamax read; Axpy, Scal, Copy, Swap write only the strided elements.
		var dot, bound, asum, ss float64
		maxv, maxi := -1.0, 0
		for i := 0; i < n; i++ {
			dot += float64(x[i*sx]) * float64(y[i*sy])
			bound += math.Abs(float64(x[i*sx]) * float64(y[i*sy]))
			asum += math.Abs(float64(x[i*sx]))
			ss += float64(x[i*sx]) * float64(x[i*sx])
			if v := math.Abs(float64(x[i*sx])); v > maxv {
				maxv, maxi = v, i
			}
		}
		if g := Dot(x, y, sx, sy, n); !near(g, dot, bound) {
			t.Fatalf("Dot n=%d strides %d,%d = %v want %v", n, sx, sy, g, dot)
		}
		if g := Asum(x, sx, n); !near(g, asum, asum) {
			t.Fatalf("Asum n=%d stride %d = %v want %v", n, sx, g, asum)
		}
		if g := Nrm2(x, sx, n); !near(g, math.Sqrt(ss), math.Sqrt(ss)) {
			t.Fatalf("Nrm2 n=%d stride %d = %v want %v", n, sx, g, math.Sqrt(ss))
		}
		wantIdx := maxi
		if n == 0 {
			wantIdx = -1
		}
		if g := Iamax(x, sx, n); g != wantIdx {
			t.Fatalf("Iamax n=%d stride %d = %d want %d (x %v)", n, sx, g, wantIdx, x)
		}

		check := func(name string, got []float32, want func(i int) float64, s int) {
			for i := range got {
				w := float64(got[i]) // positions off the stride must not change
				if i%s == 0 && i/s < n {
					w = want(i / s)
				}
				if i%s != 0 || i/s >= n {
					continue
				}
				if !near(got[i], w, math.Abs(w)) {
					t.Fatalf("%s n=%d strides %d,%d element %d = %v want %v", name, n, sx, sy, i/s, got[i], w)
				}
			}
		}
		keep := func(name string, before, after []float32, s int) {
			for i := range before {
				if (i%s != 0 || i/s >= n) && before[i] != after[i] {
					t.Fatalf("%s n=%d stride %d touched element %d off the stride", name, n, s, i)
				}
			}
		}
		y0, x0 := append([]float32(nil), y...), append([]float32(nil), x...)
		Axpy(y, x, sy, sx, n, alpha)
		check("Axpy", y, func(i int) float64 { return float64(alpha)*float64(x0[i*sx]) + float64(y0[i*sy]) }, sy)
		keep("Axpy", y0, y, sy)
		copy(y, y0)
		Scal(y, sy, n, alpha)
		check("Scal", y, func(i int) float64 { return float64(alpha) * float64(y0[i*sy]) }, sy)
		keep("Scal", y0, y, sy)
		copy(y, y0)
		Copy(y, x, sy, sx, n)
		check("Copy", y, func(i int) float64 { return float64(x0[i*sx]) }, sy)
		keep("Copy", y0, y, sy)
		copy(y, y0)
		Swap(x, y, sx, sy, n)
		for i := 0; i < n; i++ {
			if x[i*sx] != y0[i*sy] || y[i*sy] != x0[i*sx] {
				t.Fatalf("Swap n=%d strides %d,%d: element %d not exchanged", n, sx, sy, i)
			}
		}
		keep("Swap x", x0, x, sx)
		keep("Swap y", y0, y, sy)
	}
}

// A norm is representable when its square is not: Nrm2 of 1e20-sized elements is about 1.4e20 (float32 goes to 3.4e38), of 1e-25-sized
// ones about 1.4e-25 (float32 normals start at 1e-38). BLAS scales for exactly this.
func TestNrm2OfLargeAndSmallElements(t *testing.T) {
	for _, mag := range []float32{1e20, 1e30, 1e-20, 1e-25, 1e-30} {
		x := []float32{mag, mag, mag, mag}
		want := 2 * float64(mag)
		if g := Nrm2(x, 1, 4); math.IsInf(float64(g), 0) || math.Abs(float64(g)-want) > 1e-5*want {
			t.Errorf("Nrm2 of four %g = %v, want %g", mag, g, want)
		}
	}
}

// --- level 2 ---------------------------------------------------------------------------------------------------------------

func dims(r *rand.Rand, max int) (m, n int) { return r.Intn(max + 1), r.Intn(max + 1) }

func TestGemvAgainstFloat64(t *testing.T) {
	r := rand.New(rand.NewSource(2))
	nan := float32(math.NaN())
	for it := 0; it < 600; it++ {
		M, N := dims(r, 6)
		ld := N + r.Intn(3)
		if ld == 0 {
			ld = 1
		}
		a := fill(r, M*ld+1)
		alpha, beta := coefs[r.Intn(len(coefs))], coefs[r.Intn(len(coefs))]
		for _, trans := range []bool{false, true} {
			xl, yl := N, M
			if trans {
				xl, yl = M, N
			}
			x := fill(r, xl+1)
			y := fill(r, yl+1)
			if beta == 0 && yl > 0 {
				y[0] = nan // beta = 0 overwrites y, whatever it held
			}
			y0 := append([]float32(nil), y...)
			if trans {
				Gemv_T(y, a, x, ld, M, N, alpha, beta)
			} else {
				Gemv_N(y, a, x, ld, M, N, alpha, beta)
			}
			for i := 0; i < yl; i++ {
				var sum, bound float64
				for j := 0; j < xl; j++ {
					var av float64
					if trans {
						av = float64(a[j*ld+i])
					} else {
						av = float64(a[i*ld+j])
					}
					sum += av * float64(x[j])
					bound += math.Abs(av * float64(x[j]))
				}
				want := float64(alpha) * sum
				if beta != 0 {
					want += float64(beta) * float64(y0[i])
				}
				if !near(y[i], want, math.Abs(float64(alpha))*bound+betaBound(beta, y0[i])) {
					t.Fatalf("Gemv trans=%v M=%d N=%d ld=%d alpha=%v beta=%v: y[%d] = %v want %v", trans, M, N, ld, alpha, beta, i, y[i], want)
				}
			}
			if y[yl] != y0[yl] {
				t.Fatalf("Gemv trans=%v wrote past y", trans)
			}
		}
	}
}

func TestGerAgainstFloat64(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	for it := 0; it < 300; it++ {
		M, N := dims(r, 6)
		ld := N + r.Intn(3)
		if ld == 0 {
			ld = 1
		}
		a := fill(r, M*ld+1)
		a0 := append([]float32(nil), a...)
		x, y := fill(r, M+1), fill(r, N+1)
		alpha := coefs[r.Intn(len(coefs))]
		Ger(a, x, y, ld, M, N, alpha)
		for i := 0; i < M; i++ {
			for j := 0; j < ld; j++ {
				want, term := float64(a0[i*ld+j]), 0.0
				if j < N {
					term = float64(alpha) * float64(x[i]) * float64(y[j])
					want += term
				}
				if !near(a[i*ld+j], want, math.Abs(want)+math.Abs(term)) {
					t.Fatalf("Ger M=%d N=%d ld=%d alpha=%v: A[%d][%d] = %v want %v", M, N, ld, alpha, i, j, a[i*ld+j], want)
				}
			}
		}
	}
}

func inTri(i, j int, upper bool) bool {
	if upper {
		return j >= i
	}
	return j <= i
}

// Symv reads one triangle only: the other holds NaN and must not be read.
func TestSymvAgainstFloat64(t *testing.T) {
	r := rand.New(rand.NewSource(4))
	nan := float32(math.NaN())
	for it := 0; it < 300; it++ {
		N := r.Intn(7)
		ld := N + r.Intn(3)
		if ld == 0 {
			ld = 1
		}
		for _, uplo := range []byte{'U', 'L'} {
			upper := uplo == 'U'
			a := make([]float32, N*ld+1)
			for i := 0; i < N; i++ {
				for j := 0; j < ld; j++ {
					if j < N && inTri(i, j, upper) {
						a[i*ld+j] = rnd(r)
					} else {
						a[i*ld+j] = nan
					}
				}
			}
			x, y := fill(r, N+1), fill(r, N+1)
			alpha, beta := coefs[r.Intn(len(coefs))], coefs[r.Intn(len(coefs))]
			y0 := append([]float32(nil), y...)
			Symv(y, a, x, ld, N, alpha, beta, uplo)
			for i := 0; i < N; i++ {
				var sum, bound float64
				for j := 0; j < N; j++ {
					ii, jj := i, j
					if !inTri(ii, jj, upper) {
						ii, jj = jj, ii
					}
					v := float64(a[ii*ld+jj]) * float64(x[j])
					sum += v
					bound += math.Abs(v)
				}
				want := float64(alpha)*sum + float64(beta)*float64(y0[i])
				if beta == 0 {
					want = float64(alpha) * sum
				}
				if !near(y[i], want, math.Abs(float64(alpha))*bound+betaBound(beta, y0[i])) {
					t.Fatalf("Symv uplo=%c N=%d ld=%d alpha=%v beta=%v: y[%d] = %v want %v", uplo, N, ld, alpha, beta, i, y[i], want)
				}
			}
		}
	}
}

// triElem is A[i][j] of the triangular matrix: 0 outside the triangle, 1 on a unit diagonal.
func triElem(a []float32, ld, i, j int, upper, unit bool) float64 {
	if i == j && unit {
		return 1
	}
	if !inTri(i, j, upper) {
		return 0
	}
	return float64(a[i*ld+j])
}

func triMatrix(r *rand.Rand, n, ld int, upper bool) []float32 {
	a := make([]float32, n*ld+1)
	for i := 0; i < n; i++ {
		for j := 0; j < ld; j++ {
			if j < n && inTri(i, j, upper) {
				a[i*ld+j] = rnd(r)
			} else {
				a[i*ld+j] = float32(math.NaN()) // outside the triangle: not to be read
			}
		}
	}
	return a
}

func TestTrmvAgainstFloat64(t *testing.T) {
	r := rand.New(rand.NewSource(5))
	for it := 0; it < 300; it++ {
		N := r.Intn(7)
		ld := N + r.Intn(3)
		if ld == 0 {
			ld = 1
		}
		for _, uplo := range []byte{'U', 'L'} {
			for _, trans := range []byte{'N', 'T'} {
				for _, diag := range []byte{'N', 'U'} {
					upper, unit := uplo == 'U', diag == 'U'
					a := triMatrix(r, N, ld, upper)
					if unit { // the diagonal is not read either
						for i := 0; i < N; i++ {
							a[i*ld+i] = float32(math.NaN())
						}
					}
					x := fill(r, N+1)
					for _, inPlace := range []bool{false, true} {
						xin := append([]float32(nil), x...)
						y := make([]float32, N+1)
						if inPlace {
							y = append([]float32(nil), x...)
							Trmv(y, a, y, ld, N, uplo, trans, diag)
						} else {
							Trmv(y, a, x, ld, N, uplo, trans, diag)
						}
						for i := 0; i < N; i++ {
							var sum, bound float64
							for j := 0; j < N; j++ {
								e := triElem(a, ld, i, j, upper, unit)
								if trans == 'T' {
									e = triElem(a, ld, j, i, upper, unit)
								}
								sum += e * float64(xin[j])
								bound += math.Abs(e * float64(xin[j]))
							}
							if !near(y[i], sum, bound) {
								t.Fatalf("Trmv %c%c%c N=%d ld=%d inPlace=%v: y[%d] = %v want %v", uplo, trans, diag, N, ld, inPlace, i, y[i], sum)
							}
						}
					}
				}
			}
		}
	}
}

// --- level 3 ---------------------------------------------------------------------------------------------------------------

func gemmCase(t *testing.T, r *rand.Rand, name string, transA, transB bool, call func(c, a, b []float32, ldC, ldA, ldB, M, N, K int, alpha, beta float32)) {
	nan := float32(math.NaN())
	for it := 0; it < 400; it++ {
		// K = 0 is left out: C = beta*C there, but tensor/eager pins that such a product leaves dst as it was (owner ruling needed)
		M, N, K := r.Intn(6), r.Intn(6), 1+r.Intn(5)
		rowsA, colsA := M, K
		if transA {
			rowsA, colsA = K, M
		}
		rowsB, colsB := K, N
		if transB {
			rowsB, colsB = N, K
		}
		ldA, ldB, ldC := max(colsA, 1)+r.Intn(3), max(colsB, 1)+r.Intn(3), max(N, 1)+r.Intn(3)
		a, b, c := fill(r, rowsA*ldA+1), fill(r, rowsB*ldB+1), fill(r, M*ldC+1)
		alpha, beta := coefs[r.Intn(len(coefs))], coefs[r.Intn(len(coefs))]
		if beta == 0 && M > 0 && N > 0 {
			c[0] = nan // beta = 0 overwrites C
		}
		c0 := append([]float32(nil), c...)
		call(c, a, b, ldC, ldA, ldB, M, N, K, alpha, beta)
		for i := 0; i < M; i++ {
			for j := 0; j < ldC; j++ {
				if j >= N {
					if c[i*ldC+j] != c0[i*ldC+j] && !(c0[i*ldC+j] != c0[i*ldC+j]) {
						t.Fatalf("%s wrote past column N: C[%d][%d]", name, i, j)
					}
					continue
				}
				var sum, bound float64
				for k := 0; k < K; k++ {
					var av, bv float64
					if transA {
						av = float64(a[k*ldA+i])
					} else {
						av = float64(a[i*ldA+k])
					}
					if transB {
						bv = float64(b[j*ldB+k])
					} else {
						bv = float64(b[k*ldB+j])
					}
					sum += av * bv
					bound += math.Abs(av * bv)
				}
				want := float64(alpha) * sum
				if beta != 0 {
					want += float64(beta) * float64(c0[i*ldC+j])
				}
				if !near(c[i*ldC+j], want, math.Abs(float64(alpha))*bound+betaBound(beta, c0[i*ldC+j])) {
					t.Fatalf("%s M=%d N=%d K=%d ld=%d,%d,%d alpha=%v beta=%v: C[%d][%d] = %v want %v", name, M, N, K, ldA, ldB, ldC, alpha, beta, i, j, c[i*ldC+j], want)
				}
			}
		}
	}
}

func TestGemmAgainstFloat64(t *testing.T) {
	gemmCase(t, rand.New(rand.NewSource(6)), "Gemm_NN", false, false, Gemm_NN)
	gemmCase(t, rand.New(rand.NewSource(7)), "Gemm_NT", false, true, Gemm_NT)
	gemmCase(t, rand.New(rand.NewSource(8)), "Gemm_TN", true, false, Gemm_TN)
	gemmCase(t, rand.New(rand.NewSource(9)), "Gemm_TT", true, true, Gemm_TT)
}

// Syrk updates one triangle of C; the other triangle is left as it was.
func TestSyrkAgainstFloat64(t *testing.T) {
	r := rand.New(rand.NewSource(10))
	for it := 0; it < 300; it++ {
		N, K := r.Intn(6), 1+r.Intn(5) // K = 0: see TestGemmAgainstFloat64
		ldA, ldC := max(K, 1)+r.Intn(3), max(N, 1)+r.Intn(3)
		for _, uplo := range []byte{'U', 'L'} {
			upper := uplo == 'U'
			a, c := fill(r, N*ldA+1), fill(r, N*ldC+1)
			alpha, beta := coefs[r.Intn(len(coefs))], coefs[r.Intn(len(coefs))]
			c0 := append([]float32(nil), c...)
			Syrk(c, a, ldC, ldA, N, K, alpha, beta, uplo)
			for i := 0; i < N; i++ {
				for j := 0; j < ldC; j++ {
					if j >= N || !inTri(i, j, upper) {
						if c[i*ldC+j] != c0[i*ldC+j] {
							t.Fatalf("Syrk %c N=%d K=%d beta=%v changed C[%d][%d] outside the triangle", uplo, N, K, beta, i, j)
						}
						continue
					}
					var sum, bound float64
					for k := 0; k < K; k++ {
						v := float64(a[i*ldA+k]) * float64(a[j*ldA+k])
						sum += v
						bound += math.Abs(v)
					}
					want := float64(alpha)*sum + float64(beta)*float64(c0[i*ldC+j])
					if beta == 0 {
						want = float64(alpha) * sum
					}
					if !near(c[i*ldC+j], want, math.Abs(float64(alpha))*bound+betaBound(beta, c0[i*ldC+j])) {
						t.Fatalf("Syrk %c N=%d K=%d ld=%d,%d alpha=%v beta=%v: C[%d][%d] = %v want %v", uplo, N, K, ldA, ldC, alpha, beta, i, j, c[i*ldC+j], want)
					}
				}
			}
		}
	}
}

// Trmm: C = alpha*op(A)*B + beta*C for side 'L' (A is M x M), C = alpha*B*op(A) + beta*C for side 'R' (A is N x N).
func TestTrmmAgainstFloat64(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	for it := 0; it < 200; it++ {
		M, N := 1+r.Intn(5), 1+r.Intn(5)
		for _, side := range []byte{'L', 'R'} {
			for _, uplo := range []byte{'U', 'L'} {
				for _, trans := range []byte{'N', 'T'} {
					for _, diag := range []byte{'N', 'U'} {
						n := M
						if side == 'R' {
							n = N
						}
						upper, unit := uplo == 'U', diag == 'U'
						ldA, ldB, ldC := n+r.Intn(2), N+r.Intn(2), N+r.Intn(2)
						a := triMatrix(r, n, ldA, upper)
						if unit {
							for i := 0; i < n; i++ {
								a[i*ldA+i] = float32(math.NaN())
							}
						}
						b, c := fill(r, M*ldB+1), fill(r, M*ldC+1)
						alpha, beta := coefs[1+r.Intn(len(coefs)-1)], coefs[r.Intn(len(coefs))]
						c0 := append([]float32(nil), c...)
						Trmm(c, a, b, ldC, ldA, ldB, M, N, alpha, beta, side, uplo, trans, diag)
						op := func(i, j int) float64 {
							if trans == 'T' {
								return triElem(a, ldA, j, i, upper, unit)
							}
							return triElem(a, ldA, i, j, upper, unit)
						}
						for i := 0; i < M; i++ {
							for j := 0; j < N; j++ {
								var sum, bound float64
								if side == 'L' {
									for k := 0; k < M; k++ {
										v := op(i, k) * float64(b[k*ldB+j])
										sum += v
										bound += math.Abs(v)
									}
								} else {
									for k := 0; k < N; k++ {
										v := float64(b[i*ldB+k]) * op(k, j)
										sum += v
										bound += math.Abs(v)
									}
								}
								want := float64(alpha) * sum
								if beta != 0 {
									want += float64(beta) * float64(c0[i*ldC+j])
								}
								if !near(c[i*ldC+j], want, math.Abs(float64(alpha))*bound+betaBound(beta, c0[i*ldC+j])) {
									t.Fatalf("Trmm %c%c%c%c M=%d N=%d alpha=%v beta=%v: C[%d][%d] = %v want %v", side, uplo, trans, diag, M, N, alpha, beta, i, j, c[i*ldC+j], want)
								}
							}
						}
					}
				}
			}
		}
	}
}

var _ = fmt.Sprint
