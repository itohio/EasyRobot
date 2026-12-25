package eager

import (
	"fmt"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/types/shape"
)

// panicText is what f panics with, as text; it fails the test if f does not panic.
func panicText(t *testing.T, f func()) string {
	t.Helper()
	var text string
	func() {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatal("did not panic")
			}
			text = fmt.Sprint(r)
		}()
		f()
	}()
	return text
}

// A panic text begins with the name of the method that panicked, so that the caller finds the call that was wrong.
func TestPanicTextsNameTheMethodThatPanicked(t *testing.T) {
	m := FromFloat32(shape.NewShape(2, 2), []float32{1, 2, 3, 4})
	other := FromFloat32(shape.NewShape(3), []float32{1, 2, 3})
	for _, c := range []struct {
		name string
		call func()
		want string
	}{
		{"FillFunc shape", func() { m.FillFunc(other, func() float64 { return 1 }) }, "tensor.FillFunc: destination shape mismatch"},
		{"ArgMax dim", func() { m.ArgMax(nil, 5) }, "tensor.ArgMax: dimension 5 out of range"},
		{"ArgMin dim", func() { m.ArgMin(nil, 5) }, "tensor.ArgMin: dimension 5 out of range"},
		{"L2Normalize dim", func() { m.L2Normalize(nil, 2) }, "tensor.L2Normalize: dimension 2 out of range"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := panicText(t, c.call); !strings.HasPrefix(got, c.want) {
				t.Errorf("panic text %q does not begin with %q", got, c.want)
			}
		})
	}
}

// Pad and PadTo share one body; each panic text names the one the caller called.
func TestPadPanicTextsNameTheMethodCalled(t *testing.T) {
	m := FromFloat32(shape.NewShape(2, 2), []float32{1, 2, 3, 4})
	for _, c := range []struct {
		name string
		call func()
		want string
	}{
		{"Pad count", func() { m.Pad(nil, []int{1}, 0) }, "tensor.Pad: padding must have 4 elements"},
		{"PadTo count", func() { m.PadTo(nil, []int{1}, 0) }, "tensor.PadTo: padding must have 4 elements"},
		{"Pad negative", func() { m.Pad(nil, []int{-1, 0, 0, 0}, 0) }, "tensor.Pad: padding values must be non-negative"},
		{"PadTo negative", func() { m.PadTo(nil, []int{-1, 0, 0, 0}, 0) }, "tensor.PadTo: padding values must be non-negative"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := panicText(t, c.call); !strings.HasPrefix(got, c.want) {
				t.Errorf("panic text %q does not begin with %q", got, c.want)
			}
		})
	}
}

// A helper that serves one public method keeps that method's name in its texts, which is what the caller called.
func TestHelperPanicTextsNameThePublicMethod(t *testing.T) {
	m := FromFloat32(shape.NewShape(2, 2), []float32{1, 2, 3, 4})
	k := FromFloat32(shape.NewShape(3, 3), make([]float32, 9))
	for _, c := range []struct {
		name string
		call func()
		want string
	}{
		{"MatMul K", func() { m.MatMul(nil, k) }, "tensor.MatMul: dimension mismatch"},
		{"MatMulTransposed K", func() { m.MatMulTransposed(nil, k, false, false) }, "tensor.MatMulTransposed: dimension mismatch"},
		{"Conv2DTransposed input", func() { m.Conv2DTransposed(nil, k, nil, []int{1, 1}, []int{0, 0}) }, "tensor.Conv2DTransposed: input must be 4D"},
		{"L2Normalize dim", func() { m.L2Normalize(nil, 2) }, "tensor.L2Normalize: dimension 2 out of range"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := panicText(t, c.call); !strings.HasPrefix(got, c.want) {
				t.Errorf("panic text %q does not begin with %q", got, c.want)
			}
		})
	}
}

// ArgMax and ArgMin refuse a nil shape (nil result), a rank-0 tensor and a dimension out of range in their own bodies,
// before they call prepareArgmax, which therefore never sees those inputs.
func TestArgMaxAndArgMinGuardTheirOwnInputs(t *testing.T) {
	var none Tensor
	scalar := Tensor{shape: shape.Shape{}} // non-nil shape of rank 0
	m := FromFloat32(shape.NewShape(2, 2), []float32{1, 2, 3, 4})
	if none.ArgMax(nil, 0) != nil || none.ArgMin(nil, 0) != nil {
		t.Error("a tensor without a shape must give a nil result")
	}
	for _, c := range []struct {
		name string
		call func()
		want string
	}{
		{"ArgMax rank 0", func() { scalar.ArgMax(nil, 0) }, "tensor.ArgMax: dimension 0 out of range"},
		{"ArgMin rank 0", func() { scalar.ArgMin(nil, 0) }, "tensor.ArgMin: dimension 0 out of range"},
		{"ArgMax negative", func() { m.ArgMax(nil, -1) }, "tensor.ArgMax: dimension -1 out of range"},
		{"ArgMin negative", func() { m.ArgMin(nil, -1) }, "tensor.ArgMin: dimension -1 out of range"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := panicText(t, c.call); !strings.HasPrefix(got, c.want) {
				t.Errorf("panic text %q does not begin with %q", got, c.want)
			}
		})
	}
}
