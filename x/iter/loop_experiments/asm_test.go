package loop_experiments

import (
	"math"
	"testing"
)

// closeTo: the kernels may fuse a multiply and an add (arm64's compiler does), so compare to float32 rounding.
func closeTo(got, want float32) bool {
	return math.Abs(float64(got-want)) <= 1e-5*math.Max(1, math.Abs(float64(want)))
}

// Each assembly kernel (the hand-written one on amd64, the Go one elsewhere) computes what its comment says, for
// lengths on both sides of the unroll factor, so a benchmark that names it measures the right work.
func TestAsmKernelsComputeWhatTheyAreDeclaredToDo(t *testing.T) {
	square1 := func(x float32) float32 { return x*x + 1 }
	for _, n := range []int{1, 2, 3, 4, 5, 7, 8, 9, 31, 1000} {
		src := make([]float32, n)
		for i := range src {
			src[i] = float32(i)*0.37 - 3
		}
		for name, run := range map[string]func(dst []float32){
			"asmOpLoop":         func(dst []float32) { asmOpLoop(&dst[0], &src[0], n, op) },
			"asmOpLoopUnrolled": func(dst []float32) { asmOpLoopUnrolled(&dst[0], &src[0], n, op) },
			"asmOpDirect":       func(dst []float32) { asmOpDirect(&dst[0], &src[0], n) },
			"asmOpUnrolled":     func(dst []float32) { asmOpUnrolled(&dst[0], &src[0], n) },
		} {
			dst := make([]float32, n+1)
			dst[n] = -77 // one past the end: must stay untouched
			run(dst)
			for i := 0; i < n; i++ {
				if want := square1(src[i]); !closeTo(dst[i], want) {
					t.Fatalf("%s n=%d: dst[%d] = %v, want %v", name, n, i, dst[i], want)
				}
			}
			if dst[n] != -77 {
				t.Fatalf("%s n=%d wrote past the end: dst[n] = %v", name, n, dst[n])
			}
		}
	}
}

func TestAsmMatMulIsTheProduct(t *testing.T) {
	for _, d := range [][3]int{{1, 1, 1}, {3, 5, 7}, {8, 8, 8}, {13, 4, 9}, {2, 1, 6}} {
		m, k, n := d[0], d[1], d[2]
		A, B := make([]float32, m*k), make([]float32, k*n)
		for i := range A {
			A[i] = float32(i%7) - 2.5
		}
		for i := range B {
			B[i] = float32(i%5)*0.5 - 1
		}
		got, want := make([]float32, m*n+1), make([]float32, m*n)
		for i := range got {
			got[i] = 99 // asmMatMul zeroes C itself
		}
		got[m*n] = -77
		asmMatMul(&got[0], &A[0], &B[0], m, k, n)
		MatMulNaive(want, A, B, m, k, n)
		for i := range want {
			if !closeTo(got[i], want[i]) {
				t.Fatalf("%dx%dx%d: C[%d] = %v, want %v", m, k, n, i, got[i], want[i])
			}
		}
		if got[m*n] != -77 {
			t.Fatalf("%dx%dx%d wrote past C: %v", m, k, n, got[m*n])
		}
	}
}
