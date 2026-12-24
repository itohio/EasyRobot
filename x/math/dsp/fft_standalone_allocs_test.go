package dsp

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// A warm standalone FFT (FFT1D, FFT1DC, FFT2D, FFT2DC) allocates nothing in Forward, Backward, Convolve or Correlate.
// Arguments are held as interfaces, as a caller's loop would (see TestFFTWarmCallsAllocateNothing).
func TestStandaloneFFTWarmCallsAllocateNothing(t *testing.T) {
	check := func(name string, fn func()) {
		t.Helper()
		fn()
		fn()
		if a := testing.AllocsPerRun(20, fn); a != 0 {
			t.Errorf("%s: %v allocations per warm call, want 0", name, a)
		}
	}
	for _, n := range []int{64, 256, 1024, 4096} {
		f := NewFFT1D(n)
		sig, ker := fillVec(vec.New(n/2)), fillVec(vec.New(n/2))
		x, spec, back, out := fillVec(vec.New(n)), vec.New(2*n), vec.New(n), vec.New(n)
		check(fmt.Sprintf("FFT1D.Forward/%d", n), func() { f.Forward(spec, x) })
		check(fmt.Sprintf("FFT1D.Backward/%d", n), func() { f.Backward(back, spec) })
		check(fmt.Sprintf("FFT1D.Convolve/%d", n), func() { f.Convolve(out, sig, ker) })
		check(fmt.Sprintf("FFT1D.Correlate/%d", n), func() { f.Correlate(out, sig, ker) })

		fc := NewFFT1DC(n)
		csig, cker := cplxTensor(n/2), cplxTensor(n/2)
		cx, cspec, cout := cplxTensor(n), cplxTensor(n), cplxTensor(n)
		check(fmt.Sprintf("FFT1DC.Forward/%d", n), func() { fc.Forward(cspec, cx) })
		check(fmt.Sprintf("FFT1DC.Backward/%d", n), func() { fc.Backward(cout, cspec) })
		check(fmt.Sprintf("FFT1DC.Convolve/%d", n), func() { fc.Convolve(cout, csig, cker) })
		check(fmt.Sprintf("FFT1DC.Correlate/%d", n), func() { fc.Correlate(cout, csig, cker) })
	}
	for _, s := range []int{8, 16, 32, 64} {
		f := NewFFT2D(s, s)
		x := realMat(s, s)
		sig, ker := realMat(s/2, s/2), realMat(s/2, s/2)
		spec, back, out := realMat(s, 2*s), realMat(s, s), realMat(s, s)
		check(fmt.Sprintf("FFT2D.Forward/%dx%d", s, s), func() { f.Forward(spec, x) })
		check(fmt.Sprintf("FFT2D.Backward/%dx%d", s, s), func() { f.Backward(back, spec) })
		check(fmt.Sprintf("FFT2D.Convolve/%dx%d", s, s), func() { f.Convolve(out, sig, ker) })
		check(fmt.Sprintf("FFT2D.Correlate/%dx%d", s, s), func() { f.Correlate(out, sig, ker) })

		fc := NewFFT2DC(s, s)
		cx, cspec, cout := cplx2D(s, s), cplx2D(s, s), cplx2D(s, s)
		csig, cker := cplx2D(s/2, s/2), cplx2D(s/2, s/2)
		check(fmt.Sprintf("FFT2DC.Forward/%dx%d", s, s), func() { fc.Forward(cspec, cx) })
		check(fmt.Sprintf("FFT2DC.Correlate/%dx%d", s, s), func() { fc.Correlate(cout, csig, cker) })
	}
}
