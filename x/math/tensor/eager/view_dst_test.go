package eager

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// A Slice view shares its parent's memory but starts at an offset (and, for a slice of a column range, has the parent's
// strides). An operation that takes a view as its destination, receiver or operand must read and write at the view,
// not at the start of the parent. TestOpsOnSliceViews runs each operation below four ways and compares with the same
// operation on separate contiguous tensors:
//   - dst is a row view (offset, contiguous): the parent's other rows must keep their sentinel value;
//   - dst is a column view (offset, strided);
//   - the receiver is a row view, or a column view;
//   - the operand is a row view, or a column view.

const viewSentinel = -77

type viewOp struct {
	name string
	// shapes of the receiver, the operand and the result
	a, b, out shape.Shape
	run       func(a, b, dst types.Tensor) types.Tensor
}

// stridedInputUnsupported are the operations that read their operands as if they were contiguous (a defect of its own: not
// about the offset, and not in the four operations ER-READ-CODE-21B fixes): the column view receiver and operand cases
// skip them. Listed in ER-READ-CODE-21B.
var stridedInputUnsupported = map[string]bool{"MatMul": true}

func viewOps() []viewOp {
	e := shape.NewShape(2, 4)
	return []viewOp{
		{"Copy", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return dst.Copy(a) }},
		{"Add", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Add(dst, b) }},
		{"Subtract", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Subtract(dst, b) }},
		{"Multiply", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Multiply(dst, b) }},
		{"Divide", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Divide(dst, b) }},
		{"AddScaled", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.AddScaled(dst, b, 0.5) }},
		{"ScalarMul", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.ScalarMul(dst, 3) }},
		{"AddScalar", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.AddScalar(dst, 3) }},
		{"Square", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Square(dst) }},
		{"Sqrt", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Sqrt(dst) }},
		{"Exp", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Exp(dst) }},
		{"Negative", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Negative(dst) }},
		{"ReLU of the receiver", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.ReLU(dst) }},
		{"ReLU", e, e, e, func(a, b, dst types.Tensor) types.Tensor {
			diff := New(types.FP32, a.Shape())
			return a.Subtract(diff, b).ReLU(dst)
		}},
		{"Sigmoid", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Sigmoid(dst) }},
		{"Tanh", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Tanh(dst) }},
		{"Greater", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Greater(dst, b) }},
		{"Fill", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return dst.Fill(dst, 5) }},
		{"MatMul", shape.NewShape(2, 3), shape.NewShape(3, 4), e, func(a, b, dst types.Tensor) types.Tensor { return a.MatMul(dst, b) }},
		{"Sum over rows", e, e, shape.NewShape(4), func(a, b, dst types.Tensor) types.Tensor { return a.Sum(dst, []int{0}) }},
	}
}

// filled returns a tensor of the shape with distinct, positive, non-integer values that depend on seed.
func filled(s shape.Shape, seed int) Tensor {
	t := New(types.FP32, s)
	for i := 0; i < t.Size(); i++ {
		t.SetAt(0.5+0.25*float64((i*7+seed*3)%11), i)
	}
	return t
}

// rowView returns a view of a parent with twice the rows of s, covering the second half of them (a non-zero offset),
// and the parent, which holds sentinels everywhere but the view when fill is false and a copy of src in the view when not nil.
func rowView(s shape.Shape, src types.Tensor) (parent, view Tensor) {
	ps := s.Clone()
	ps[0] *= 2
	parent = New(types.FP32, ps)
	for i := 0; i < parent.Size(); i++ {
		parent.SetAt(viewSentinel, i)
	}
	view = parent.Slice(nil, 0, s[0], s[0]).(Tensor)
	if src != nil {
		for i := 0; i < src.Size(); i++ {
			view.SetAt(src.At(i), i)
		}
	}
	return parent, view
}

// columnView returns a view of the right half of the columns of a parent that has twice the columns of s (offset and
// strides both non-trivial), for a result of rank 2.
func columnView(s shape.Shape) (parent, view Tensor) {
	ps := s.Clone()
	ps[len(ps)-1] *= 2
	parent = New(types.FP32, ps)
	for i := 0; i < parent.Size(); i++ {
		parent.SetAt(viewSentinel, i)
	}
	last := len(s) - 1
	view = parent.Slice(nil, last, s[last], s[last]).(Tensor)
	return parent, view
}

// columnViewOf returns a column view (offset and strides) holding the values of src, a rank 2 tensor.
func columnViewOf(src types.Tensor) Tensor {
	_, v := columnView(src.Shape())
	sh := src.Shape()
	for r := 0; r < sh[0]; r++ {
		for c := 0; c < sh[1]; c++ {
			v.SetAt(src.At(r, c), r, c)
		}
	}
	return v
}

func close32(a, b float64) bool { return math.Abs(a-b) <= 1e-5*math.Max(1, math.Abs(b)) }

func guardView(t *testing.T, f func()) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			t.Errorf("panics: %v", r)
		}
	}()
	f()
}

func TestOpsOnSliceViews(t *testing.T) {
	defer deadline(t)()
	for _, op := range viewOps() {
		op := op
		a, b := filled(op.a, 1), filled(op.b, 2)
		want := New(types.FP32, op.out)
		op.run(a, b, want)

		t.Run(op.name+"/dst row view", func(t *testing.T) {
			guardView(t, func() {
				parent, dst := rowView(op.out, nil)
				op.run(a, b, dst)
				half := parent.Size() / 2
				for i := 0; i < half; i++ {
					if got := parent.At(i); got != viewSentinel {
						t.Fatalf("parent[%d] = %v: the first half of the parent was written (want it untouched, %v)", i, got, float64(viewSentinel))
					}
				}
				for i := 0; i < want.Size(); i++ {
					if got := parent.At(half + i); !close32(got, want.At(i)) {
						t.Fatalf("view element %d = %v, want %v", i, got, want.At(i))
					}
				}
			})
		})
		t.Run(op.name+"/dst column view", func(t *testing.T) {
			if len(op.out) != 2 {
				t.Skip("rank 1 result has no column view")
			}
			guardView(t, func() {
				parent, dst := columnView(op.out)
				op.run(a, b, dst)
				cols := op.out[1]
				for r := 0; r < op.out[0]; r++ {
					for c := 0; c < cols; c++ {
						if got := parent.At(r, c); got != viewSentinel {
							t.Fatalf("parent[%d,%d] = %v: the left columns were written (want them untouched)", r, c, got)
						}
						if got := parent.At(r, cols+c); !close32(got, want.At(r, c)) {
							t.Fatalf("view[%d,%d] = %v, want %v", r, c, got, want.At(r, c))
						}
					}
				}
			})
		})
		t.Run(op.name+"/receiver row view", func(t *testing.T) {
			guardView(t, func() {
				_, av := rowView(op.a, a)
				got := New(types.FP32, op.out)
				op.run(av, b, got)
				for i := 0; i < want.Size(); i++ {
					if !close32(got.At(i), want.At(i)) {
						t.Fatalf("element %d = %v, want %v", i, got.At(i), want.At(i))
					}
				}
			})
		})
		t.Run(op.name+"/receiver column view", func(t *testing.T) {
			if stridedInputUnsupported[op.name] {
				t.Skip("the operation reads strided operands as contiguous (listed in ER-READ-CODE-21B)")
			}
			guardView(t, func() {
				got := New(types.FP32, op.out)
				op.run(columnViewOf(a), b, got)
				for i := 0; i < want.Size(); i++ {
					if !close32(got.At(i), want.At(i)) {
						t.Fatalf("element %d = %v, want %v", i, got.At(i), want.At(i))
					}
				}
			})
		})
		t.Run(op.name+"/operand column view", func(t *testing.T) {
			if stridedInputUnsupported[op.name] {
				t.Skip("the operation reads strided operands as contiguous (listed in ER-READ-CODE-21B)")
			}
			guardView(t, func() {
				got := New(types.FP32, op.out)
				op.run(a, columnViewOf(b), got)
				for i := 0; i < want.Size(); i++ {
					if !close32(got.At(i), want.At(i)) {
						t.Fatalf("element %d = %v, want %v", i, got.At(i), want.At(i))
					}
				}
			})
		})
		t.Run(op.name+"/operand row view", func(t *testing.T) {
			guardView(t, func() {
				_, bv := rowView(op.b, b)
				got := New(types.FP32, op.out)
				op.run(a, bv, got)
				for i := 0; i < want.Size(); i++ {
					if !close32(got.At(i), want.At(i)) {
						t.Fatalf("element %d = %v, want %v", i, got.At(i), want.At(i))
					}
				}
			})
		})
	}
}

// TestMatMulTransposedWithOffsetOperand: an operand that is a view (non-zero offset) multiplies like the same values in a
// tensor of their own, for all four transpose combinations.
func TestMatMulTransposedWithOffsetOperand(t *testing.T) {
	defer deadline(t)()
	for i, c := range combos {
		a, b := operands(uint32(100+i), nil, 4, 6, 5, c.ta, c.tb)
		pad := values(5, 3)
		ao := Tensor{shape: a.shape, data: append(pad, a.data.([]float32)...), offset: 3}
		want := a.MatMulTransposed(nil, b, c.ta, c.tb)
		got := ao.MatMulTransposed(nil, b, c.ta, c.tb)
		for k := 0; k < want.Size(); k++ {
			if got.At(k) != want.At(k) {
				t.Fatalf("%s: element %d = %v, want %v", c.name, k, got.At(k), want.At(k))
			}
		}
	}
}
