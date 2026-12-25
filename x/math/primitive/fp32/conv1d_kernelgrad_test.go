package fp32

import (
	"math"
	"math/rand"
	"testing"
)

// TestConv1DKernelGrad_MatchesDefinition compares Conv1DKernelGrad with the definition
// dK[oc,ic,k] = sum over b, o of dOut[b,oc,o] * in[b,ic,o*stride+k-pad], for several channel counts, strides and paddings.
func TestConv1DKernelGrad_MatchesDefinition(t *testing.T) {
	r := rand.New(rand.NewSource(11))
	for _, c := range []struct{ batch, inC, outC, inLen, kLen, stride, pad int }{
		{1, 1, 1, 5, 3, 1, 1},
		{2, 2, 3, 7, 3, 1, 1},
		{2, 3, 2, 8, 2, 2, 0},
		{3, 2, 4, 9, 3, 2, 1},
	} {
		outLen := (c.inLen+2*c.pad-c.kLen)/c.stride + 1
		in := make([]float32, c.batch*c.inC*c.inLen)
		dOut := make([]float32, c.batch*c.outC*outLen)
		for i := range in {
			in[i] = float32(2*r.Float64() - 1)
		}
		for i := range dOut {
			dOut[i] = float32(2*r.Float64() - 1)
		}
		got := make([]float32, c.outC*c.inC*c.kLen)
		Conv1DKernelGrad(got, in, dOut, c.batch, c.inC, c.outC, c.inLen, outLen, c.kLen, c.stride, c.pad)
		for oc := 0; oc < c.outC; oc++ {
			for ic := 0; ic < c.inC; ic++ {
				for k := 0; k < c.kLen; k++ {
					var want float64
					for b := 0; b < c.batch; b++ {
						for o := 0; o < outLen; o++ {
							i := o*c.stride + k - c.pad
							if i < 0 || i >= c.inLen {
								continue
							}
							want += float64(dOut[(b*c.outC+oc)*outLen+o]) * float64(in[(b*c.inC+ic)*c.inLen+i])
						}
					}
					if g := float64(got[(oc*c.inC+ic)*c.kLen+k]); math.Abs(g-want) > 1e-5 {
						t.Errorf("%+v: dK[%d,%d,%d] = %v, want %v", c, oc, ic, k, g, want)
					}
				}
			}
		}
	}
}
