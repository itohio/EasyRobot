//go:build amd64

package loop_experiments

// The assembly kernels, written in asm_amd64.s, asm_op_amd64.s and asm_matmul_amd64.s. Other architectures
// get the same kernels in Go from asm_other.go.

// asmOpLoop sets dst[i] = op(src[i]) for i in [0, n); op is called from assembly.
func asmOpLoop(dst, src *float32, n int, op func(float32) float32)

// asmOpLoopUnrolled is asmOpLoop with the loop unrolled four times.
func asmOpLoopUnrolled(dst, src *float32, n int, op func(float32) float32)

// asmOpDirect sets dst[i] = src[i]*src[i] + 1 for i in [0, n), without calling a function.
func asmOpDirect(dst, src *float32, n int)

// asmOpUnrolled is asmOpDirect with the loop unrolled four times.
func asmOpUnrolled(dst, src *float32, n int)

// asmMatMul sets C = A * B for row-major A (m×k), B (k×n) and C (m×n).
func asmMatMul(C, A, B *float32, m, k, n int)
