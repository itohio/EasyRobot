package dsp

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// panicMessage returns what f panics with, or "" (and false) when it does not panic.
func panicMessage(f func()) (msg string, panicked bool) {
	defer func() {
		if r := recover(); r != nil {
			msg, _ = r.(string)
			panicked = true
		}
	}()
	f()
	return "", false
}

// The inputs FFT.Forward and FFT.Backward refuse are their documented contract: each panics, with its message.
func TestFFTRefusesImpossibleInputWithItsDocumentedPanic(t *testing.T) {
	mk := func(dt types.DataType, dims ...int) types.Tensor { return tensor.New(dt, shape.NewShape(dims...)) }
	cases := []struct {
		name     string
		fft      func() *FFT
		dst, src types.Tensor
		fwd, bwd string // the panic message of Forward and of Backward
	}{
		{"data types differ", func() *FFT { f := NewFFT(shape.NewShape(8), false); return &f },
			mk(types.C64, 8), mk(types.FP32, 16),
			"FFT.Forward: source and destination must have same data type",
			"FFT.Backward: source and destination must have same data type"},
		{"data type is neither FP32 nor C64", func() *FFT { f := NewFFT(shape.NewShape(8), false); return &f },
			mk(types.FP64, 8), mk(types.FP64, 8),
			"FFT: unsupported tensor data type, must be FP32 or C64",
			"FFT: unsupported tensor data type, must be FP32 or C64"},
		{"data type is not the one the FFT was first used with", func() *FFT {
			f := NewFFT(shape.NewShape(8), false)
			f.Forward(mk(types.FP32, 16), mk(types.FP32, 8))
			return &f
		}, mk(types.C64, 8), mk(types.C64, 8),
			"FFT: data type mismatch with previously locked type",
			"FFT: data type mismatch with previously locked type"},
		{"source rank differs from the FFT's", func() *FFT { f := NewFFT(shape.NewShape(8), false); return &f },
			mk(types.C64, 8), mk(types.C64, 2, 4),
			"FFT.Forward: source rank must match FFT rank",
			"FFT.Backward: source rank must match FFT rank"},
		{"destination rank differs from the FFT's", func() *FFT { f := NewFFT(shape.NewShape(8), false); return &f },
			mk(types.C64, 2, 4), mk(types.C64, 8),
			"FFT.Forward: destination rank must match FFT rank",
			"FFT.Backward: destination rank must match FFT rank"},
		{"F32 tensors of rank 2", func() *FFT { f := NewFFT(shape.NewShape(4, 4), false); return &f },
			mk(types.FP32, 4, 8), mk(types.FP32, 4, 4),
			"FFT.Forward: 2D FFT for F32 tensors requires matrix conversion, use FFT2D directly with matrices",
			"FFT.Backward: 2D IFFT for F32 tensors requires matrix conversion, use FFT2D directly with matrices"},
		{"F32 tensors of rank 3", func() *FFT { f := NewFFT(shape.NewShape(2, 2, 2), false); return &f },
			mk(types.FP32, 2, 2, 2), mk(types.FP32, 2, 2, 2),
			"FFT.Forward: rank > 2 not yet implemented",
			"FFT.Backward: rank > 2 not yet implemented"},
		{"C64 tensors of rank 3", func() *FFT { f := NewFFT(shape.NewShape(2, 2, 2), false); return &f },
			mk(types.C64, 2, 2, 2), mk(types.C64, 2, 2, 2),
			"FFT.Forward: rank > 2 not yet implemented",
			"FFT.Backward: rank > 2 not yet implemented"},
	}
	for _, c := range cases {
		if msg, ok := panicMessage(func() { c.fft().Forward(c.dst, c.src) }); !ok || msg != c.fwd {
			t.Errorf("%s: Forward panic = %q (panicked %v), want %q", c.name, msg, ok, c.fwd)
		}
		if msg, ok := panicMessage(func() { c.fft().Backward(c.dst, c.src) }); !ok || msg != c.bwd {
			t.Errorf("%s: Backward panic = %q (panicked %v), want %q", c.name, msg, ok, c.bwd)
		}
	}
}
