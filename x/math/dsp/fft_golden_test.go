package dsp

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// fftGoldenMD5 hashes, bit for bit, what FFT.Forward and FFT.Backward write over a fixed set of inputs: 1D F32 (packed
// output) and 1D C64 at every power of two from 8 to 4096 and at three sizes that round up (5, 100, 1000), 2D C64 at
// several shapes, each with and without the twiddle LUT, each called three times on the same FFT (the second and third
// call run on the warm LUT cache and temp buffer). The kernels compute with float32 multiply-adds that arm64 fuses and amd64
// does not, so the hash is recorded per architecture (both recorded on darwin; other architectures skip the test).
func fftGoldenMD5() string {
	h := md5.New()
	var b [4]byte
	put := func(v float32) {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		h.Write(b[:])
	}
	r := rand.New(rand.NewPCG(7, 8))
	rnd := func() float32 { return float32(r.Float64()*2 - 1) }

	for _, withLUT := range []bool{false, true} {
		for _, n := range []int{5, 8, 16, 32, 64, 100, 128, 256, 512, 1000, 1024, 2048, 4096} {
			p := 1
			for p < n {
				p *= 2
			}
			// F32: input n reals, output packed 2*p.
			f := NewFFT(shape.NewShape(n), withLUT)
			src := tensor.New(types.FP32, shape.NewShape(n))
			for i, s := 0, types.GetTensorData[[]float32](src); i < len(s); i++ {
				s[i] = rnd()
			}
			fwd := tensor.New(types.FP32, shape.NewShape(2*p))
			back := tensor.New(types.FP32, shape.NewShape(p))
			for call := 0; call < 3; call++ {
				f.Forward(fwd, src)
				f.Backward(back, fwd)
				for _, v := range types.GetTensorData[[]float32](fwd) {
					put(v)
				}
				for _, v := range types.GetTensorData[[]float32](back) {
					put(v)
				}
			}
			f.Release()

			// C64
			fc := NewFFT(shape.NewShape(n), withLUT)
			csrc := tensor.New(types.C64, shape.NewShape(n))
			for i, s := 0, types.GetTensorData[[]complex64](csrc); i < len(s); i++ {
				s[i] = complex(rnd(), rnd())
			}
			cfwd := tensor.New(types.C64, shape.NewShape(p))
			cback := tensor.New(types.C64, shape.NewShape(p))
			for call := 0; call < 3; call++ {
				fc.Forward(cfwd, csrc)
				fc.Backward(cback, cfwd)
				for _, d := range [][]complex64{types.GetTensorData[[]complex64](cfwd), types.GetTensorData[[]complex64](cback)} {
					for _, v := range d {
						put(real(v))
						put(imag(v))
					}
				}
			}
			fc.Release()
		}
		// 2D C64: the LUT is sized for the larger side.
		for _, rc := range [][2]int{{2, 2}, {4, 8}, {8, 8}, {16, 4}, {32, 32}, {64, 16}} {
			f2 := NewFFT(shape.NewShape(rc[0], rc[1]), withLUT)
			src := tensor.New(types.C64, shape.NewShape(rc[0], rc[1]))
			for i, s := 0, types.GetTensorData[[]complex64](src); i < len(s); i++ {
				s[i] = complex(rnd(), rnd())
			}
			fwd := tensor.New(types.C64, shape.NewShape(rc[0], rc[1]))
			back := tensor.New(types.C64, shape.NewShape(rc[0], rc[1]))
			for call := 0; call < 2; call++ {
				f2.Forward(fwd, src)
				f2.Backward(back, fwd)
				for _, d := range [][]complex64{types.GetTensorData[[]complex64](fwd), types.GetTensorData[[]complex64](back)} {
					for _, v := range d {
						put(real(v))
						put(imag(v))
					}
				}
			}
			f2.Release()
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

var fftGoldenWant = map[string]string{
	"arm64": "668697d42ba1a3c61207a1ab48f42ef5",
	"amd64": "79c2a57d50d0c68ebe47a3f6d5bcb8f0",
}

func TestFFTGolden(t *testing.T) {
	want, ok := fftGoldenWant[runtime.GOARCH]
	if !ok {
		t.Skipf("no recorded hash for %s", runtime.GOARCH)
	}
	if got := fftGoldenMD5(); got != want {
		t.Errorf("FFT outputs hash %s, recorded %s", got, want)
	}
}
