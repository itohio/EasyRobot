package fp32

import (
	"math/rand"
	"testing"
)

// BenchmarkConv1DKernelGrad times Conv1DKernelGrad, the kernel gradient of every Conv1D layer's Backward (through
// eager Tensor.Conv1DKernelGrad), at a small size and at the size of the repo's own 1D convolution benchmark
// (nn/layers BenchmarkConv1D_Matched_Backward: 1 channel to 32, length 1024, kernel 3, stride 1, pad 1).
func BenchmarkConv1DKernelGrad(b *testing.B) {
	for _, c := range []struct {
		name                                       string
		batch, inC, outC, inLen, kLen, stride, pad int
	}{
		{"small b1 1to4 len32 k3", 1, 1, 4, 32, 3, 1, 1},
		{"matched b1 1to32 len1024 k3", 1, 1, 32, 1024, 3, 1, 1},
	} {
		b.Run(c.name, func(b *testing.B) {
			r := rand.New(rand.NewSource(1))
			outLen := (c.inLen+2*c.pad-c.kLen)/c.stride + 1
			in := make([]float32, c.batch*c.inC*c.inLen)
			dOut := make([]float32, c.batch*c.outC*outLen)
			for i := range in {
				in[i] = float32(r.NormFloat64())
			}
			for i := range dOut {
				dOut[i] = float32(r.NormFloat64())
			}
			kernelGrad := make([]float32, c.outC*c.inC*c.kLen)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				Conv1DKernelGrad(kernelGrad, in, dOut, c.batch, c.inC, c.outC, c.inLen, outLen, c.kLen, c.stride, c.pad)
			}
		})
	}
}
