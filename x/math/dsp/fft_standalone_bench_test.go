package dsp

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// The standalone transforms (FFT1D, FFT1DC, FFT2D, FFT2DC): warm calls, with -benchmem. Sizes are the transform's number of
// points: 64, 256, 1024, 4096 (2D: 8x8 up to 64x64). Convolve and Correlate take two inputs of half the transform's size, so
// the result fits it exactly.

func fillVec(v vec.Vector) vec.Vector {
	for i := range v {
		v[i] = float32(i%7) - 3
	}
	return v
}

func cplxTensor(n int) types.Tensor {
	var t types.Tensor = tensor.New(types.C64, shape.NewShape(n))
	for i, s := 0, types.GetTensorData[[]complex64](t); i < len(s); i++ {
		s[i] = complex(float32(i%7)-3, float32(i%5))
	}
	return t
}

func cplx2D(r, c int) types.Tensor {
	var t types.Tensor = tensor.New(types.C64, shape.NewShape(r, c))
	for i, s := 0, types.GetTensorData[[]complex64](t); i < len(s); i++ {
		s[i] = complex(float32(i%7)-3, float32(i%5))
	}
	return t
}

func realMat(r, c int) matTypes.Matrix {
	d := make([]float32, r*c)
	for i := range d {
		d[i] = float32(i%7) - 3
	}
	var m matTypes.Matrix = mat.New(r, c, d...)
	return m
}

func BenchmarkFFT1D(b *testing.B) {
	for _, n := range []int{64, 256, 1024, 4096} {
		f := NewFFT1D(n)
		sig, ker := fillVec(vec.New(n/2)), fillVec(vec.New(n/2))
		x, spec, back, out := fillVec(vec.New(n)), vec.New(2*n), vec.New(n), vec.New(n)
		f.Forward(spec, x)
		for _, c := range []struct {
			name string
			fn   func()
		}{
			{"Forward", func() { f.Forward(spec, x) }},
			{"Backward", func() { f.Backward(back, spec) }},
			{"Convolve", func() { f.Convolve(out, sig, ker) }},
			{"Correlate", func() { f.Correlate(out, sig, ker) }},
		} {
			c.fn()
			b.Run(fmt.Sprintf("%s/%d", c.name, n), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					c.fn()
				}
			})
		}
	}
}

func BenchmarkFFT1DC(b *testing.B) {
	for _, n := range []int{64, 256, 1024, 4096} {
		f := NewFFT1DC(n)
		sig, ker := cplxTensor(n/2), cplxTensor(n/2)
		x, spec, out := cplxTensor(n), cplxTensor(n), cplxTensor(n)
		for _, c := range []struct {
			name string
			fn   func()
		}{
			{"Forward", func() { f.Forward(spec, x) }},
			{"Backward", func() { f.Backward(out, spec) }},
			{"Convolve", func() { f.Convolve(out, sig, ker) }},
			{"Correlate", func() { f.Correlate(out, sig, ker) }},
		} {
			c.fn()
			b.Run(fmt.Sprintf("%s/%d", c.name, n), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					c.fn()
				}
			})
		}
	}
}

func BenchmarkFFT2D(b *testing.B) {
	for _, s := range []int{8, 16, 32, 64} {
		f := NewFFT2D(s, s)
		x := realMat(s, s)
		sig, ker := realMat(s/2, s/2), realMat(s/2, s/2)
		spec, back, out := realMat(s, 2*s), realMat(s, s), realMat(s, s)
		f.Forward(spec, x)
		for _, c := range []struct {
			name string
			fn   func()
		}{
			{"Forward", func() { f.Forward(spec, x) }},
			{"Backward", func() { f.Backward(back, spec) }},
			{"Convolve", func() { f.Convolve(out, sig, ker) }},
			{"Correlate", func() { f.Correlate(out, sig, ker) }},
		} {
			c.fn()
			b.Run(fmt.Sprintf("%s/%dx%d", c.name, s, s), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					c.fn()
				}
			})
		}
	}
}

func BenchmarkFFT2DC(b *testing.B) {
	for _, s := range []int{8, 16, 32, 64} {
		f := NewFFT2DC(s, s)
		x, spec, out := cplx2D(s, s), cplx2D(s, s), cplx2D(s, s)
		sig, ker := cplx2D(s/2, s/2), cplx2D(s/2, s/2)
		for _, c := range []struct {
			name string
			fn   func()
		}{
			{"Forward", func() { f.Forward(spec, x) }},
			{"Correlate", func() { f.Correlate(out, sig, ker) }},
		} {
			c.fn()
			b.Run(fmt.Sprintf("%s/%dx%d", c.name, s, s), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					c.fn()
				}
			})
		}
	}
}
