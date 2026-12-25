package mat

import (
	"math"
	"math/rand"
	"testing"
)

// A * Inverse(A) is the identity for a matrix of order 3 to 8 that needs several row exchanges: a permutation matrix
// with a little noise, so the largest entry of every column is off the diagonal. The LU factors record the exchanges
// in the order they were made; the inverse has to undo them in that order, not the reverse. (Orders 1 and 2 have at
// most one exchange and cannot tell.)
func TestInverseOfAMatrixThatNeedsRowExchanges(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(11))
	for n := 3; n <= 8; n++ {
		for range 40 {
			a := make([][]float64, n)
			for i := range a {
				a[i] = make([]float64, n)
				for j := range a[i] {
					a[i][j] = 0.1 * float64(float32(r.NormFloat64()))
				}
			}
			for i, j := range r.Perm(n) {
				a[i][j] += 3
			}
			inv := New(n, n)
			if err := (f64(a)).toM().Inverse(inv); err != nil {
				t.Fatalf("n=%d: %v", n, err)
			}
			iv := make(f64, n)
			for i := range iv {
				iv[i] = make([]float64, n)
				for j := range iv[i] {
					iv[i][j] = float64(inv[i][j])
				}
			}
			p := mulF(a, iv)
			for i := range p {
				for j := range p[i] {
					want := 0.0
					if i == j {
						want = 1
					}
					if d := math.Abs(p[i][j] - want); !(d <= 1e-4) {
						t.Fatalf("n=%d: (A * A^-1)[%d][%d] = %g, want %g", n, i, j, p[i][j], want)
					}
				}
			}
		}
	}
}

type f64 [][]float64

func (a f64) toM() Matrix {
	m := New(len(a), len(a[0]))
	for i := range a {
		for j := range a[i] {
			m[i][j] = float32(a[i][j])
		}
	}
	return m
}

func mulF(a, b f64) f64 {
	c := make(f64, len(a))
	for i := range c {
		c[i] = make([]float64, len(b[0]))
		for j := range c[i] {
			for k := range b {
				c[i][j] += a[i][k] * b[k][j]
			}
		}
	}
	return c
}
