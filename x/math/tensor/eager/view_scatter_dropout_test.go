package eager

import (
	"math/rand"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// scatterIndex is the int32 index of the ScatterAdd rows: a [1, 2, 2, 2] tensor of linear positions in a [1, 2, 3, 3]
// destination, with two entries on the same position.
func scatterIndex() Tensor {
	return FromArray(shape.NewShape(1, 2, 2, 2), []int32{0, 4, 4, 8, 9, 13, 15, 17})
}

// viewGapOps are the rows of TestOpsOnSliceViews for SoftmaxGrad, ScatterAdd (the values are the operand, the receiver only
// gives its shape, the destination is cleared first) and DropoutMask (it fills its receiver in place with a fixed
// random sequence, so the same view and contiguous runs draw the same numbers).
func viewGapOps() []viewOp {
	sh := shape.NewShape
	vals, dstShape := sh(1, 2, 2, 2), sh(1, 2, 3, 3)
	e := sh(2, 4)
	return []viewOp{
		{"ScatterAdd values", vals, dstShape, dstShape, func(a, b, dst types.Tensor) types.Tensor {
			return b.ScatterAdd(dst, scatterIndex(), a)
		}},
		{"SoftmaxGrad dim 0", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.SoftmaxGrad(dst, b, 0) }},
		{"SoftmaxGrad dim 1", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.SoftmaxGrad(dst, b, 1) }},
		{"DropoutMask", e, e, e, func(a, b, dst types.Tensor) types.Tensor {
			return dst.Copy(a.(Tensor).DropoutMask(0.5, 2, rand.New(rand.NewSource(7))))
		}},
	}
}

// ScatterAdd must read its index and values, and write its destination, where the tensors are: through a view's
// offset and strides, clearing only the destination's own elements, never the rest of the parent.
func TestScatterAddOnIndexAndDstViews(t *testing.T) {
	defer deadline(t)()
	sh := shape.NewShape
	src := New(types.FP32, sh(1, 2, 3, 3))
	vals := filled(sh(1, 2, 2, 2), 1)
	want := New(types.FP32, sh(1, 2, 3, 3))
	src.ScatterAdd(want, scatterIndex(), vals)

	t.Run("index column view", func(t *testing.T) {
		saved := viewDType
		viewDType = types.INT32
		defer func() { viewDType = saved }()
		_, idx := columnView(sh(1, 2, 2, 2))
		contiguous := scatterIndex()
		eachIndex(sh(1, 2, 2, 2), func(i []int) { idx.SetAt(contiguous.At(i...), i...) })
		got := New(types.FP32, sh(1, 2, 3, 3))
		guardView(t, func() { src.ScatterAdd(got, idx, vals) })
		for i := 0; i < want.Size(); i++ {
			if got.At(i) != want.At(i) {
				t.Fatalf("element %d = %v, want %v", i, got.At(i), want.At(i))
			}
		}
	})
	t.Run("dst row view", func(t *testing.T) {
		parent, dst := rowView(sh(1, 2, 3, 3), nil)
		guardView(t, func() { src.ScatterAdd(dst, scatterIndex(), vals) })
		half := parent.Size() / 2
		for i := 0; i < half; i++ {
			if parent.At(i) != viewSentinel() {
				t.Fatalf("parent[%d] = %v: the part of the parent outside the view was written", i, parent.At(i))
			}
		}
		for i := 0; i < want.Size(); i++ {
			if parent.At(half+i) != want.At(i) {
				t.Fatalf("view element %d = %v, want %v", i, parent.At(half+i), want.At(i))
			}
		}
	})
}

// DropoutMask fills the receiver in place: a view receiver is filled at the view, and the parent keeps its other
// elements; the numbers are drawn in the order of the elements, as for a contiguous tensor.
func TestDropoutMaskOnViews(t *testing.T) {
	defer deadline(t)()
	sh := shape.NewShape
	want := New(types.FP32, sh(2, 4))
	want.DropoutMask(0.5, 2, rand.New(rand.NewSource(7)))
	for name, mk := range map[string]func() (Tensor, Tensor){
		"row view":    func() (Tensor, Tensor) { return rowView(sh(2, 4), nil) },
		"column view": func() (Tensor, Tensor) { return columnView(sh(2, 4)) },
	} {
		t.Run(name, func(t *testing.T) {
			parent, view := mk()
			guardView(t, func() { view.DropoutMask(0.5, 2, rand.New(rand.NewSource(7))) })
			inView := 0
			eachIndex(sh(2, 4), func(idx []int) {
				if got := view.At(idx...); got != want.At(idx...) {
					t.Errorf("view%v = %v, want %v", idx, got, want.At(idx...))
				}
				inView++
			})
			written := 0
			for i := 0; i < parent.Size(); i++ {
				if v := parent.At(i); v != viewSentinel() {
					written++
				}
			}
			if written != inView {
				t.Errorf("%d elements of the parent changed, want exactly the %d of the view", written, inView)
			}
		})
	}
}

// Softmax names both shapes and the dimension when the destination does not fit, and the dimension and shape when
// the dimension does not exist.
func TestSoftmaxShapeMessages(t *testing.T) {
	m := New(types.FP32, shape.NewShape(2, 3))
	wrong := New(types.FP32, shape.NewShape(3, 2))
	got := panicText(t, func() { m.Softmax(1, wrong) })
	for _, part := range []string{"tensor.Softmax", "dim 1", "[2 3]", "[3 2]"} {
		if !strings.Contains(got, part) {
			t.Errorf("destination message %q does not name %q", got, part)
		}
	}
	got = panicText(t, func() { m.Softmax(2, nil) })
	for _, part := range []string{"tensor.Softmax", "dimension 2", "[2 3]"} {
		if !strings.Contains(got, part) {
			t.Errorf("dimension message %q does not name %q", got, part)
		}
	}
}
