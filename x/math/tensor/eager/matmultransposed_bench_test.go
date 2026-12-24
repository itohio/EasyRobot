package eager

import (
	"fmt"
	"testing"
)

// BenchmarkTensorMatMulTransposed_Calls times the method on sizes where the call's own overhead shows
// (4x4: a few dozen multiply-adds) and where the kernel dominates (64x64), for each transposition, 2D and
// batched, with and without a destination.
func BenchmarkTensorMatMulTransposed_Calls(b *testing.B) {
	for _, c := range []struct {
		name  string
		batch []int
		n     int
	}{{"2D_4x4", nil, 4}, {"2D_16x16", nil, 16}, {"2D_64x64", nil, 64}, {"batched_8x4x4", []int{8}, 4}, {"batched_8x16x16", []int{8}, 16}} {
		for _, k := range combos {
			a, o := operands(1, c.batch, c.n, c.n, c.n, k.ta, k.tb)
			dst := garbage(resultShape(c.batch, c.n, c.n)...)
			b.Run(fmt.Sprintf("%s_%s", c.name, k.name), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					a.MatMulTransposed(nil, o, k.ta, k.tb)
				}
			})
			b.Run(fmt.Sprintf("%s_%s_dst", c.name, k.name), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					a.MatMulTransposed(dst, o, k.ta, k.tb)
				}
			})
		}
	}
}
