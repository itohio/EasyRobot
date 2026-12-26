package fp32

import (
	"math"
	"math/rand"
	"testing"
)

// Gemm_* and Syrk document C = alpha*op(A)*op(B) + beta*C (Syrk: alpha*A*A^T + beta*C, one triangle). With K = 0 the product
// is the zero matrix, so C must come out as beta*C; beta = 0 overwrites C, whatever it held (BLAS: C is not read then).
func TestGemmAndSyrkWithNoInnerElementsScaleC(t *testing.T) {
	type gemm func(c, a, b []float32, ldC, ldA, ldB, M, N, K int, alpha, beta float32)
	variants := []struct {
		name string
		f    gemm
	}{{"NN", Gemm_NN}, {"NT", Gemm_NT}, {"TN", Gemm_TN}, {"TT", Gemm_TT}}
	r := rand.New(rand.NewSource(3))
	const M, N, ldC = 3, 4, 6
	for _, v := range variants {
		for _, beta := range []float32{0, 0.5, -1, 1} {
			for _, alpha := range []float32{2, 0} {
				c := make([]float32, M*ldC)
				for i := range c {
					c[i] = r.Float32()*4 - 2
				}
				if beta == 0 {
					c[1] = float32(math.NaN()) // inside the M x N block
				}
				pad := c[N] // an element of the ld padding: never touched
				want := append([]float32(nil), c...)
				for i := 0; i < M; i++ {
					for j := 0; j < N; j++ {
						if beta == 0 {
							want[i*ldC+j] = 0
						} else {
							want[i*ldC+j] *= beta
						}
					}
				}
				v.f(c, nil, nil, ldC, 1, N, M, N, 0, alpha, beta)
				for i := range c {
					if c[i] != want[i] {
						t.Errorf("Gemm_%s K=0 alpha=%v beta=%v: c[%d] = %v, want %v", v.name, alpha, beta, i, c[i], want[i])
						break
					}
				}
				if c[N] != pad {
					t.Errorf("Gemm_%s K=0: padding element changed", v.name)
				}
			}
		}
	}
	for _, uplo := range []byte{'U', 'L'} {
		for _, beta := range []float32{0, 0.5, -1, 1} {
			const n, ld = 4, 6
			c := make([]float32, n*ld)
			for i := range c {
				c[i] = r.Float32()*4 - 2
			}
			if beta == 0 {
				c[0] = float32(math.NaN()) // on the diagonal
			}
			want := append([]float32(nil), c...)
			for i := 0; i < n; i++ {
				for j := 0; j < n; j++ {
					if (uplo == 'U') == (j >= i) || i == j {
						if beta == 0 {
							want[i*ld+j] = 0
						} else {
							want[i*ld+j] *= beta
						}
					}
				}
			}
			Syrk(c, nil, ld, 1, n, 0, 2, beta, uplo)
			for i := range c {
				if c[i] != want[i] {
					t.Errorf("Syrk %c K=0 beta=%v: c[%d] = %v, want %v", uplo, beta, i, c[i], want[i])
					break
				}
			}
		}
	}
}
