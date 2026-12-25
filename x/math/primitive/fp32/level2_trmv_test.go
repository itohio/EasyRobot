package fp32

import (
	"math"
	"math/rand"
	"testing"
)

// trmvNaive is y = op(A)*x for the triangle of a that uplo names, op = transpose when trans is 'T', and a unit diagonal
// when diag is 'U'; the entries of a outside the triangle are never read.
func trmvNaive(a, x []float32, ldA, n int, uplo, trans, diag byte) []float32 {
	at := func(i, j int) float32 { // element (i,j) of the triangular matrix A
		if i == j && diag == 'U' {
			return 1
		}
		if (uplo == 'U' && j >= i) || (uplo == 'L' && j <= i) {
			return a[i*ldA+j]
		}
		return 0
	}
	y := make([]float32, n)
	for i := 0; i < n; i++ {
		var sum float64
		for j := 0; j < n; j++ {
			e := at(i, j)
			if trans == 'T' {
				e = at(j, i)
			}
			sum += float64(e) * float64(x[j])
		}
		y[i] = float32(sum)
	}
	return y
}

// Trmv matches the definition for every uplo, trans and diag, with a padded leading dimension, and gives the same result
// when y is x (as its doc says).
func TestTrmvMatchesDefinition(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	near := func(a, b float32) bool { return math.Abs(float64(a-b)) <= 1e-4*(1+math.Abs(float64(b))) }
	for _, n := range []int{1, 2, 3, 5, 8} {
		ldA := n + 2
		a := make([]float32, n*ldA)
		for i := range a { // garbage outside the triangle must not matter
			a[i] = float32(r.NormFloat64())
		}
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(r.NormFloat64())
		}
		for _, uplo := range []byte{'U', 'L'} {
			for _, trans := range []byte{'N', 'T'} {
				for _, diag := range []byte{'N', 'U'} {
					want := trmvNaive(a, x, ldA, n, uplo, trans, diag)
					y := make([]float32, n)
					Trmv(y, a, x, ldA, n, uplo, trans, diag)
					inPlace := append([]float32(nil), x...)
					Trmv(inPlace, a, inPlace, ldA, n, uplo, trans, diag)
					for i := range want {
						if !near(y[i], want[i]) {
							t.Errorf("n=%d uplo=%c trans=%c diag=%c: y=%v want %v", n, uplo, trans, diag, y, want)
							break
						}
					}
					for i := range want {
						if !near(inPlace[i], want[i]) {
							t.Errorf("n=%d uplo=%c trans=%c diag=%c in place: y=%v want %v", n, uplo, trans, diag, inPlace, want)
							break
						}
					}
				}
			}
		}
	}
}
