//go:build !amd64

package loop_experiments

import "unsafe"

// The kernels of asm_amd64.go in Go, for every other architecture, so the package builds everywhere and
// each benchmark that names an assembly variant measures the same work (the Go compiler's, not hand-written
// SSE).

func asmOpLoop(dst, src *float32, n int, op func(float32) float32) {
	d, s := unsafe.Slice(dst, n), unsafe.Slice(src, n)
	for i := range d {
		d[i] = op(s[i])
	}
}

func asmOpLoopUnrolled(dst, src *float32, n int, op func(float32) float32) {
	d, s := unsafe.Slice(dst, n), unsafe.Slice(src, n)
	i := 0
	for ; i+4 <= n; i += 4 {
		d[i], d[i+1], d[i+2], d[i+3] = op(s[i]), op(s[i+1]), op(s[i+2]), op(s[i+3])
	}
	for ; i < n; i++ {
		d[i] = op(s[i])
	}
}

func asmOpDirect(dst, src *float32, n int) {
	d, s := unsafe.Slice(dst, n), unsafe.Slice(src, n)
	for i := range d {
		d[i] = s[i]*s[i] + 1
	}
}

func asmOpUnrolled(dst, src *float32, n int) {
	d, s := unsafe.Slice(dst, n), unsafe.Slice(src, n)
	i := 0
	for ; i+4 <= n; i += 4 {
		d[i], d[i+1], d[i+2], d[i+3] = s[i]*s[i]+1, s[i+1]*s[i+1]+1, s[i+2]*s[i+2]+1, s[i+3]*s[i+3]+1
	}
	for ; i < n; i++ {
		d[i] = s[i]*s[i] + 1
	}
}

func asmMatMul(C, A, B *float32, m, k, n int) {
	if m == 0 || k == 0 || n == 0 {
		return
	}
	c, a, b := unsafe.Slice(C, m*n), unsafe.Slice(A, m*k), unsafe.Slice(B, k*n)
	for i := 0; i < m; i++ {
		cRow := c[i*n : i*n+n]
		clear(cRow)
		for l := 0; l < k; l++ {
			av := a[i*k+l]
			bRow := b[l*n : l*n+n]
			for j := range cRow {
				cRow[j] += av * bRow[j]
			}
		}
	}
}
