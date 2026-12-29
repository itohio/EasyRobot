package dsp

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"math"
	"math/rand/v2"
	"runtime"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// standaloneGoldenMD5 hashes, bit for bit, what the standalone transforms write: FFT1D, FFT1DC, FFT2D and FFT2DC, Forward,
// Backward, Convolve and Correlate (the 2D complex one has Forward and Correlate), at 8..4096 points (2D: 4x4 to 64x64),
// plus sizes that do not fill the transform (odd lengths, a non-square shape). Correlate writes the full lag layout
// (zero lag at index n2-1; see fft_lags.go).
// Each call runs twice on the same object, so the second runs on whatever the first left in it. Recorded per architecture (arm64 fuses the float32 multiply-add).
func standaloneGoldenMD5() string {
	h := md5.New()
	var b [4]byte
	put := func(v float32) {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		h.Write(b[:])
	}
	r := rand.New(rand.NewPCG(11, 12))
	rnd := func() float32 { return float32(r.Float64()*2 - 1) }
	rvec := func(n int) vec.Vector {
		v := vec.New(n)
		for i := range v {
			v[i] = rnd()
		}
		return v
	}
	hashVec := func(v vec.Vector) {
		for _, x := range v {
			put(x)
		}
	}
	rten := func(dims ...int) types.Tensor {
		var t types.Tensor = tensor.New(types.C64, shape.NewShape(dims...))
		for i, s := 0, types.GetTensorData[[]complex64](t); i < len(s); i++ {
			s[i] = complex(rnd(), rnd())
		}
		return t
	}
	zten := func(dims ...int) types.Tensor {
		var t types.Tensor = tensor.New(types.C64, shape.NewShape(dims...))
		return t
	}
	hashTen := func(t types.Tensor) {
		for _, c := range types.GetTensorData[[]complex64](t) {
			put(real(c))
			put(imag(c))
		}
	}
	rmat := func(rows, cols int) matTypes.Matrix {
		d := make([]float32, rows*cols)
		for i := range d {
			d[i] = rnd()
		}
		var m matTypes.Matrix = mat.New(rows, cols, d...)
		return m
	}
	zmat := func(rows, cols int) matTypes.Matrix {
		var m matTypes.Matrix = mat.New(rows, cols, make([]float32, rows*cols)...)
		return m
	}
	hashMat := func(m matTypes.Matrix) {
		for _, x := range m.Flat() {
			put(x)
		}
	}

	// 1D real: a transform of n points; Convolve/Correlate inputs sig+ker-1 round up to n.
	for _, c := range [][3]int{{8, 4, 5}, {64, 32, 33}, {256, 128, 129}, {1024, 512, 513}, {4096, 2048, 2049}, {8, 5, 3}} {
		n, sl, kl := c[0], c[1], c[2]
		if sl+kl-1 > n {
			kl = n - sl + 1
		}
		f := NewFFT1D(n)
		x, spec, back := rvec(n), vec.New(2*n), vec.New(n)
		sig, ker := rvec(sl), rvec(kl)
		for call := 0; call < 2; call++ {
			f.Forward(spec, x)
			f.Backward(back, spec)
			cv, co := vec.New(n), vec.New(n)
			f.Convolve(cv, sig, ker)
			f.Correlate(co, sig, ker)
			hashVec(spec)
			hashVec(back)
			hashVec(cv)
			hashVec(co)
		}
	}
	// 1D complex.
	for _, c := range [][3]int{{8, 4, 5}, {64, 32, 33}, {256, 128, 129}, {1024, 512, 513}, {4096, 2048, 2049}, {8, 5, 3}, {16, 8, 8}} {
		n, sl, kl := c[0], c[1], c[2]
		if sl+kl-1 > n {
			kl = n - sl + 1
		}
		f := NewFFT1DC(n)
		x, spec, back := rten(n), zten(n), zten(n)
		sig, ker := rten(sl), rten(kl)
		for call := 0; call < 2; call++ {
			f.Forward(spec, x)
			f.Backward(back, spec)
			cv, co := zten(n), zten(n)
			f.Convolve(cv, sig, ker)
			f.Correlate(co, sig, ker)
			hashTen(spec)
			hashTen(back)
			hashTen(cv)
			hashTen(co)
		}
	}
	// 1D complex on a transform that does not fit the operands: Convolve and Correlate use FFTs of the result's size.
	for _, c := range [][3]int{{4, 5, 3}, {8, 3, 2}, {4, 6, 6}, {16, 3, 3}} {
		n, sl, kl := c[0], c[1], c[2]
		resultLen := sl + kl - 1
		out := 1
		for out < resultLen {
			out *= 2
		}
		if out < n {
			out = n
		}
		f := NewFFT1DC(n)
		sig, ker := rten(sl), rten(kl)
		for call := 0; call < 2; call++ {
			cv, co := zten(out), zten(out)
			f.Convolve(cv, sig, ker)
			f.Correlate(co, sig, ker)
			hashTen(cv)
			hashTen(co)
		}
	}
	// 2D real: s x s (and 8 x 16); Convolve/Correlate inputs of about half the side.
	for _, c := range [][6]int{{4, 4, 2, 2, 3, 3}, {8, 8, 4, 4, 5, 5}, {16, 16, 8, 8, 9, 9}, {32, 32, 16, 16, 17, 17}, {64, 64, 32, 32, 33, 33}, {8, 16, 5, 9, 4, 8}} {
		rows, cols := c[0], c[1]
		f := NewFFT2D(rows, cols)
		x, spec, back := rmat(rows, cols), zmat(rows, 2*cols), zmat(rows, cols)
		sig, ker := rmat(c[2], c[3]), rmat(c[4], c[5])
		for call := 0; call < 2; call++ {
			f.Forward(spec, x)
			f.Backward(back, spec)
			cv, co := zmat(rows, cols), zmat(rows, cols)
			f.Convolve(cv, sig, ker)
			f.Correlate(co, sig, ker)
			hashMat(spec)
			hashMat(back)
			hashMat(cv)
			hashMat(co)
		}
	}
	// 2D complex: Forward and Correlate.
	for _, c := range [][6]int{{4, 4, 2, 2, 3, 3}, {8, 8, 4, 4, 5, 5}, {16, 16, 8, 8, 9, 9}, {32, 32, 16, 16, 17, 17}, {64, 64, 32, 32, 33, 33}, {8, 16, 5, 9, 4, 8}} {
		rows, cols := c[0], c[1]
		f := NewFFT2DC(rows, cols)
		x, spec := rten(rows, cols), zten(rows, cols)
		sig, ker := rten(c[2], c[3]), rten(c[4], c[5])
		for call := 0; call < 2; call++ {
			f.Forward(spec, x)
			co := zten(rows, cols)
			f.Correlate(co, sig, ker)
			hashTen(spec)
			hashTen(co)
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

var standaloneGoldenWant = map[string]string{
	"arm64": "24e29656d865a3e07a88921d0159bfb6",
	"amd64": "bd03c66b36c9cc3a5e6c4579a6f86d63",
}

func TestStandaloneFFTGolden(t *testing.T) {
	want, ok := standaloneGoldenWant[runtime.GOARCH]
	if !ok {
		t.Skipf("no recorded hash for %s", runtime.GOARCH)
	}
	if got := standaloneGoldenMD5(); got != want {
		t.Errorf("standalone FFT outputs hash %s, recorded %s", got, want)
	}
}

// One FFT1DC or FFT2DC serving operands of changing shapes writes what a fresh one writes for each: what Convolve and
// Correlate keep (FFT and spectra of the last shape) does not leak into the next.
func TestStandaloneFFTReusedAcrossShapes(t *testing.T) {
	r := rand.New(rand.NewPCG(5, 6))
	ten := func(dims ...int) types.Tensor {
		var x types.Tensor = tensor.New(types.C64, shape.NewShape(dims...))
		for i, s := 0, types.GetTensorData[[]complex64](x); i < len(s); i++ {
			s[i] = complex(float32(r.Float64()), float32(r.Float64()))
		}
		return x
	}
	zero := func(dims ...int) types.Tensor {
		var x types.Tensor = tensor.New(types.C64, shape.NewShape(dims...))
		clear(types.GetTensorData[[]complex64](x))
		return x
	}
	same := func(a, b types.Tensor) bool {
		x, y := types.GetTensorData[[]complex64](a), types.GetTensorData[[]complex64](b)
		if len(x) != len(y) {
			return false
		}
		for i := range x {
			if x[i] != y[i] {
				return false
			}
		}
		return true
	}
	reused1 := NewFFT1DC(8)
	for _, c := range [][3]int{{8, 5, 3}, {8, 3, 2}, {8, 9, 8}, {8, 5, 3}, {8, 2, 2}, {8, 5, 8}, {8, 3, 8}, {8, 8, 3}, {8, 3, 8}} {
		sig, ker := ten(c[1]), ten(c[2])
		out := 32
		fresh := NewFFT1DC(c[0])
		a, b, c2, d := zero(out), zero(out), zero(out), zero(out)
		reused1.Convolve(a, sig, ker)
		fresh.Convolve(b, sig, ker)
		reused1.Correlate(c2, sig, ker)
		fresh.Correlate(d, sig, ker)
		if !same(a, b) {
			t.Errorf("FFT1DC.Convolve %v: reused object differs from a fresh one", c)
		}
		if !same(c2, d) {
			t.Errorf("FFT1DC.Correlate %v: reused object differs from a fresh one", c)
		}
	}
	reused2 := NewFFT2DC(8, 16)
	for _, c := range [][4]int{{5, 9, 4, 8}, {4, 9, 5, 8}, {5, 9, 4, 8}, {3, 5, 6, 12}, {5, 9, 4, 8}} {
		sig, ker := ten(c[0], c[1]), ten(c[2], c[3])
		a, b := zero(8, 16), zero(8, 16)
		reused2.Correlate(a, sig, ker)
		fresh := NewFFT2DC(8, 16)
		fresh.Correlate(b, sig, ker)
		if !same(a, b) {
			t.Errorf("FFT2DC.Correlate %v: reused object differs from a fresh one", c)
		}
	}
}
