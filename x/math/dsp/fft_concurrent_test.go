package dsp

import (
	"sync"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// An FFT owns its LUT cache and temp buffer, so FFTs of different sizes may run on different goroutines. The tensors they
// allocate come from a shared pool; run with -race to see that nothing else is shared.
func TestFFTInstancesRunConcurrently(t *testing.T) {
	sizes := []int{8, 64, 256, 1024, 4096, 100, 1000, 16}
	run := func(n int, dt types.DataType) []float32 {
		f := NewFFT(shape.NewShape(n), true)
		defer f.Release()
		p := 1
		for p < n {
			p *= 2
		}
		outN := p
		if dt == types.FP32 {
			outN = 2 * p
		}
		src, dst := tensor.New(dt, shape.NewShape(n)), tensor.New(dt, shape.NewShape(outN))
		if dt == types.FP32 {
			for i, s := 0, types.GetTensorData[[]float32](src); i < len(s); i++ {
				s[i] = float32(i%11) - 5
			}
		} else {
			for i, s := 0, types.GetTensorData[[]complex64](src); i < len(s); i++ {
				s[i] = complex(float32(i%11)-5, float32(i%3))
			}
		}
		for call := 0; call < 3; call++ {
			f.Forward(dst, src)
		}
		if dt == types.FP32 {
			return append([]float32(nil), types.GetTensorData[[]float32](dst)...)
		}
		var out []float32
		for _, v := range types.GetTensorData[[]complex64](dst) {
			out = append(out, real(v), imag(v))
		}
		return out
	}
	want := map[[2]int][]float32{}
	for _, dt := range []types.DataType{types.FP32, types.C64} {
		for _, n := range sizes {
			want[[2]int{n, int(dt)}] = run(n, dt)
		}
	}
	var wg sync.WaitGroup
	errs := make(chan string, 64)
	for g := 0; g < 4; g++ {
		for _, dt := range []types.DataType{types.FP32, types.C64} {
			for _, n := range sizes {
				wg.Add(1)
				go func() {
					defer wg.Done()
					got, w := run(n, dt), want[[2]int{n, int(dt)}]
					for i := range w {
						if got[i] != w[i] {
							errs <- "mismatch"
							return
						}
					}
				}()
			}
		}
	}
	wg.Wait()
	close(errs)
	if len(errs) > 0 {
		t.Errorf("%d concurrent runs differed from the sequential result", len(errs))
	}
}
