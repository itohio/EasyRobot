package dsp

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// A warm FFT (its LUT and temp buffer exist) allocates nothing per Forward or Backward, with and without the LUT, for a caller
// that holds its tensors as types.Tensor (a concrete eager.Tensor passed in is converted to the interface by the caller).
func TestFFTWarmCallsAllocateNothing(t *testing.T) {
	for _, dt := range []types.DataType{types.FP32, types.C64} {
		for _, withLUT := range []bool{false, true} {
			for _, n := range []int{64, 256, 1024, 4096} {
				outN := n
				if dt == types.FP32 {
					outN = 2 * n
				}
				var src types.Tensor = tensor.New(dt, shape.NewShape(n))
				var dst types.Tensor = tensor.New(dt, shape.NewShape(outN))
				f := NewFFT(shape.NewShape(n), withLUT)
				f.Forward(dst, src)
				f.Backward(src, dst)
				if a := testing.AllocsPerRun(20, func() { f.Forward(dst, src) }); a != 0 {
					t.Errorf("%v n=%d lut=%v: warm Forward allocates %v times per call, want 0", dt, n, withLUT, a)
				}
				if a := testing.AllocsPerRun(20, func() { f.Backward(src, dst) }); a != 0 {
					t.Errorf("%v n=%d lut=%v: warm Backward allocates %v times per call, want 0", dt, n, withLUT, a)
				}
				f.Release()
			}
		}
	}
}

// The same for a 2D C64 FFT: it keeps its row/column processor and its buffer between calls.
func TestFFT2DWarmCallsAllocateNothing(t *testing.T) {
	for _, withLUT := range []bool{false, true} {
		for _, rc := range [][2]int{{8, 8}, {16, 4}, {32, 32}, {64, 16}} {
			var src types.Tensor = tensor.New(types.C64, shape.NewShape(rc[0], rc[1]))
			var dst types.Tensor = tensor.New(types.C64, shape.NewShape(rc[0], rc[1]))
			f := NewFFT(shape.NewShape(rc[0], rc[1]), withLUT)
			f.Forward(dst, src)
			f.Backward(src, dst)
			if a := testing.AllocsPerRun(20, func() { f.Forward(dst, src) }); a != 0 {
				t.Errorf("%dx%d lut=%v: warm 2D Forward allocates %v times per call, want 0", rc[0], rc[1], withLUT, a)
			}
			if a := testing.AllocsPerRun(20, func() { f.Backward(src, dst) }); a != 0 {
				t.Errorf("%dx%d lut=%v: warm 2D Backward allocates %v times per call, want 0", rc[0], rc[1], withLUT, a)
			}
			f.Release()
		}
	}
}

// *eager.Tensor satisfies types.Tensor and converts to it without allocating (a pointer in an interface is not boxed), so a
// caller that holds the concrete tensors passes their addresses; a concrete eager.Tensor value converts, and allocates, on
// every call.
func TestFFTPointerArgumentsAllocateNothing(t *testing.T) {
	for _, dt := range []types.DataType{types.FP32, types.C64} {
		n := 1024
		outN := n
		if dt == types.FP32 {
			outN = 2 * n
		}
		src, dst := tensor.New(dt, shape.NewShape(n)), tensor.New(dt, shape.NewShape(outN))
		ps, pd := &src, &dst
		f := NewFFT(shape.NewShape(n), true)
		f.Forward(pd, ps)
		f.Backward(ps, pd)
		if a := testing.AllocsPerRun(20, func() { f.Forward(pd, ps) }); a != 0 {
			t.Errorf("%v: Forward with *eager.Tensor arguments allocates %v times per call, want 0", dt, a)
		}
		if a := testing.AllocsPerRun(20, func() { f.Backward(ps, pd) }); a != 0 {
			t.Errorf("%v: Backward with *eager.Tensor arguments allocates %v times per call, want 0", dt, a)
		}
	}
}
