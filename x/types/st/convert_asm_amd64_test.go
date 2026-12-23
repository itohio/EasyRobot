package st

import "testing"

// convertInt16ToFloat32Assembly is declared in convert_asm_amd64.s.
// This is REAL assembly (not a placeholder), but Go's assembler limitations
// prevent full SIMD optimization. The assembly optimizes loop structure and
// memory access patterns, but int->float conversion uses available scalar path.
// For full SIMD, consider CGO with compiler intrinsics (AVX/SSE).
func convertInt16ToFloat32Assembly(dst []float32, src []int16)

func benchmarkInt16ToFloat32Assembly(b *testing.B, src []int16) {
	dst := make([]float32, benchmarkSize)
	b.ResetTimer()
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		convertInt16ToFloat32Assembly(dst, src)
	}
}
