package fp32

import (
	"math"
	"math/rand"
	"testing"
)

// trmvBase is Trmv as it was before S40 (13866d89), kept verbatim as the reference for the cases it computed correctly:
// trans = 'N', for both triangles and both diagonals. (For trans = 'T' it ignored the transpose of the upper triangle and
// read the wrong half of the lower one, so no result of it is a reference there.)
func trmvBase(y, a, x []float32, ldA, N int, uplo, trans, diag byte) {
	if N == 0 {
		return
	}

	if uplo == 'U' || uplo == 'u' {
		// Upper triangular matrix
		if trans == 'T' || trans == 't' {
			// A^T * x (lower triangular after transpose)
			if diag == 'U' || diag == 'u' {
				// Unit diagonal
				for i := N - 1; i >= 0; i-- {
					sum := x[i]
					pa := i * ldA
					for j := i + 1; j < N; j++ {
						sum += a[pa+j] * x[j]
					}
					y[i] = sum
				}
			} else {
				// Non-unit diagonal
				for i := N - 1; i >= 0; i-- {
					sum := float32(0.0)
					pa := i * ldA
					for j := i; j < N; j++ {
						sum += a[pa+j] * x[j]
					}
					y[i] = sum
				}
			}
		} else {
			// A * x (upper triangular)
			if diag == 'U' || diag == 'u' {
				// Unit diagonal
				for i := 0; i < N; i++ {
					sum := x[i]
					pa := i * ldA
					for j := i + 1; j < N; j++ {
						sum += a[pa+j] * x[j]
					}
					y[i] = sum
				}
			} else {
				// Non-unit diagonal
				for i := 0; i < N; i++ {
					sum := float32(0.0)
					pa := i * ldA
					for j := i; j < N; j++ {
						sum += a[pa+j] * x[j]
					}
					y[i] = sum
				}
			}
		}
	} else {
		// Lower triangular matrix
		if trans == 'T' || trans == 't' {
			// A^T * x (upper triangular after transpose)
			if diag == 'U' || diag == 'u' {
				// Unit diagonal
				for i := 0; i < N; i++ {
					sum := x[i]
					for j := 0; j < i; j++ {
						sum += a[j*ldA+i] * x[j]
					}
					y[i] = sum
				}
			} else {
				// Non-unit diagonal
				for i := 0; i < N; i++ {
					sum := float32(0.0)
					for j := 0; j <= i; j++ {
						sum += a[j*ldA+i] * x[j]
					}
					y[i] = sum
				}
			}
		} else {
			// A * x (lower triangular)
			if diag == 'U' || diag == 'u' {
				// Unit diagonal
				for i := 0; i < N; i++ {
					sum := x[i]
					pa := i * ldA
					for j := 0; j < i; j++ {
						sum += a[pa+j] * x[j]
					}
					y[i] = sum
				}
			} else {
				// Non-unit diagonal
				for i := 0; i < N; i++ {
					sum := float32(0.0)
					pa := i * ldA
					for j := 0; j <= i; j++ {
						sum += a[pa+j] * x[j]
					}
					y[i] = sum
				}
			}
		}
	}
}

// With y distinct from x, Trmv gives bit-for-bit the results trmvBase gave for trans = 'N', for every n from 1 to 64,
// both triangles, both diagonals, a leading dimension equal to n and padded, and garbage outside the triangle.
func TestTrmvNoTransIsBitIdenticalToTheOldLoops(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	for n := 1; n <= 64; n++ {
		for _, pad := range []int{0, 3} {
			ld := n + pad
			a := make([]float32, n*ld)
			for i := range a {
				a[i] = float32(r.NormFloat64())
			}
			x := make([]float32, n)
			for i := range x {
				x[i] = float32(r.NormFloat64())
			}
			for _, uplo := range []byte{'U', 'L'} {
				for _, diag := range []byte{'N', 'U'} {
					want := make([]float32, n)
					got := make([]float32, n)
					for i := range want { // y starts as garbage: both overwrite it
						want[i], got[i] = 99, -99
					}
					trmvBase(want, a, x, ld, n, uplo, 'N', diag)
					Trmv(got, a, x, ld, n, uplo, 'N', diag)
					for i := range want {
						if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
							t.Fatalf("n=%d ld=%d uplo=%c diag=%c: y[%d] = %v (%08x), old loops gave %v (%08x)", n, ld, uplo, diag, i, got[i], math.Float32bits(got[i]), want[i], math.Float32bits(want[i]))
						}
					}
				}
			}
		}
	}
}
