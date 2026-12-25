package mat

import (
	"math"
	"math/rand"
	"testing"
)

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

func tF(a f64) f64 {
	c := make(f64, len(a[0]))
	for i := range c {
		c[i] = make([]float64, len(a))
		for j := range c[i] {
			c[i][j] = a[j][i]
		}
	}
	return c
}

// A+ of a wide matrix (fewer rows than columns): the Moore-Penrose conditions A A+ A = A, A+ A A+ = A+ and the symmetry
// of A A+ and A+ A, checked in float64 on the float32 result. The doc says "rectangular matrix"; the SVD it uses needs
// rows >= cols, and a wide matrix was ErrPseudoInverseFailed.
func TestPseudoInverseOfAWideMatrix(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(5))
	for _, sz := range [][2]int{{1, 3}, {2, 3}, {2, 5}, {3, 4}, {3, 6}} {
		rows, cols := sz[0], sz[1]
		for range 20 {
			a := make(f64, rows)
			for i := range a {
				a[i] = make([]float64, cols)
				for j := range a[i] {
					a[i][j] = float64(float32(r.NormFloat64()))
				}
			}
			dst := New(cols, rows)
			if err := a.toM().PseudoInverse(dst); err != nil {
				t.Fatalf("%dx%d: %v", rows, cols, err)
			}
			p := make(f64, cols)
			for i := range p {
				p[i] = make([]float64, rows)
				for j := range p[i] {
					p[i][j] = float64(dst[i][j])
				}
			}
			ap, pa := mulF(a, p), mulF(p, a)
			check := func(name string, got, want f64) {
				for i := range want {
					for j := range want[i] {
						if d := math.Abs(got[i][j] - want[i][j]); !(d <= 1e-4*(1+math.Abs(want[i][j]))) {
							t.Fatalf("%dx%d %s[%d][%d] = %g, want %g", rows, cols, name, i, j, got[i][j], want[i][j])
						}
					}
				}
			}
			check("A A+ A", mulF(ap, a), a)
			check("A+ A A+", mulF(pa, p), p)
			check("A A+ symmetric", ap, tF(ap))
			check("A+ A symmetric", pa, tF(pa))
		}
	}
}
