package dsp

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// BenchmarkFFTForward times FFT.Forward (and Backward, WarmBackward) with the twiddle LUT: Warm calls it on an FFT whose LUT and temp buffer exist
// already; First builds the FFT, calls it once and releases it, so it includes making the LUT.
func BenchmarkFFTForward(b *testing.B) {
	for _, dt := range []types.DataType{types.FP32, types.C64} {
		for _, n := range []int{64, 256, 1024, 4096} {
			outN := n
			if dt == types.FP32 {
				outN = 2 * n
			}
			// Interface-typed: tensor.New returns a struct, and passing one to Forward converts it to types.Tensor, which
			// allocates on every call; a caller that holds the interface does not pay that.
			var src types.Tensor = tensor.New(dt, shape.NewShape(n))
			var dst types.Tensor = tensor.New(dt, shape.NewShape(outN))
			if dt == types.FP32 {
				s := types.GetTensorData[[]float32](src)
				for i := range s {
					s[i] = float32(i%7) - 3
				}
			} else {
				s := types.GetTensorData[[]complex64](src)
				for i := range s {
					s[i] = complex(float32(i%7)-3, float32(i%5))
				}
			}
			b.Run(fmt.Sprintf("Warm/%v/%d", dt, n), func(b *testing.B) {
				f := NewFFT(shape.NewShape(n), true)
				f.Forward(dst, src)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					f.Forward(dst, src)
				}
			})
			b.Run(fmt.Sprintf("WarmBackward/%v/%d", dt, n), func(b *testing.B) {
				f := NewFFT(shape.NewShape(n), true)
				f.Forward(dst, src)
				f.Backward(src, dst)
				b.ReportAllocs()
				b.ResetTimer()
				for i := 0; i < b.N; i++ {
					f.Backward(src, dst)
				}
			})
			b.Run(fmt.Sprintf("First/%v/%d", dt, n), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					f := NewFFT(shape.NewShape(n), true)
					f.Forward(dst, src)
					f.Release()
				}
			})
		}
	}
}
