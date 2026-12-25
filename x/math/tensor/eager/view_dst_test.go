package eager

import (
	"fmt"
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

// viewSentinel is the value a parent holds outside the view under test: -77, or 250 for an unsigned type.
func viewSentinel() float64 {
	if viewDType == types.UINT8 {
		return 250
	}
	return -77
}

type viewOp struct {
	name string
	// shapes of the receiver, the operand and the result
	a, b, out shape.Shape
	run       func(a, b, dst types.Tensor) types.Tensor
}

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
		{"ReLU6", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.ReLU6(dst) }},
		{"LeakyReLU", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.LeakyReLU(dst, 0.1) }},
		{"ELU", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.ELU(dst, 1.5) }},
		{"Softplus", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Softplus(dst) }},
		{"Swish", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Swish(dst) }},
		{"GELU", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.GELU(dst) }},
		{"Softmax dim 1", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Softmax(1, dst) }},
		{"Softmax dim 0", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Softmax(0, dst) }},
		{"ReLUGrad", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.ReLUGrad(dst, b) }},
		{"SigmoidGrad", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.SigmoidGrad(dst, b) }},
		{"TanhGrad", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.TanhGrad(dst, b) }},
		{"Pow", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Pow(dst, 2) }},
		{"Log", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Log(dst) }},
		{"Abs", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Abs(dst) }},
		{"Sign", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Sign(dst) }},
		{"Cos", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Cos(dst) }},
		{"Sin", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Sin(dst) }},
		{"SubScalar", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.SubScalar(dst, 3) }},
		{"MulScalar", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.MulScalar(dst, 3) }},
		{"DivScalar", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.DivScalar(dst, 3) }},
		{"Less", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Less(dst, b) }},
		{"Equal", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Equal(dst, b) }},
		{"GreaterScalar", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.GreaterScalar(dst, 1.5) }},
		{"Mean over rows", e, e, shape.NewShape(4), func(a, b, dst types.Tensor) types.Tensor { return a.Mean(dst, []int{0}) }},
		{"Max over columns", e, e, shape.NewShape(2), func(a, b, dst types.Tensor) types.Tensor { return a.Max(dst, []int{1}) }},
		{"L2Normalize dim 1", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.L2Normalize(dst, 1) }},
		{"MatMulTransposed NN", shape.NewShape(2, 3), shape.NewShape(3, 4), shape.NewShape(2, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.MatMulTransposed(dst, b, false, false)
		}},
		{"MatMulTransposed TN", shape.NewShape(3, 2), shape.NewShape(3, 4), shape.NewShape(2, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.MatMulTransposed(dst, b, true, false)
		}},
		{"MatMulTransposed NT", shape.NewShape(2, 3), shape.NewShape(4, 3), shape.NewShape(2, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.MatMulTransposed(dst, b, false, true)
		}},
		{"MatMulTransposed TT", shape.NewShape(3, 2), shape.NewShape(4, 3), shape.NewShape(2, 4), func(a, b, dst types.Tensor) types.Tensor {
			return a.MatMulTransposed(dst, b, true, true)
		}},
		{"Sigmoid", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Sigmoid(dst) }},
		{"Tanh", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Tanh(dst) }},
		{"Greater", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return a.Greater(dst, b) }},
		{"Fill", e, e, e, func(a, b, dst types.Tensor) types.Tensor { return dst.Fill(dst, 5) }},
		{"MatMul", shape.NewShape(2, 3), shape.NewShape(3, 4), e, func(a, b, dst types.Tensor) types.Tensor { return a.MatMul(dst, b) }},
		{"Sum over rows", e, e, shape.NewShape(4), func(a, b, dst types.Tensor) types.Tensor { return a.Sum(dst, []int{0}) }},
	}
}

// signedOps get inputs of both signs (every other element negated), so that both branches of the activation run.
var signedOps = map[string]bool{
	"ReLU": true, "ReLU of the receiver": true, "Sigmoid": true, "Tanh": true, "ReLU6": true, "LeakyReLU": true, "ELU": true, "Softplus": true,
	"Swish": true, "GELU": true, "Softmax dim 1": true, "Softmax dim 0": true, "ReLUGrad": true, "SigmoidGrad": true, "TanhGrad": true,
}

// filled returns a tensor of the shape with distinct, positive, non-integer values that depend on seed.
//
// The tensors of the view tests are of viewDType (FP32 unless TestOpsOnSliceViewsDtypes sets another): for an integer type
// the values are the integers 1 to 11.
func filled(s shape.Shape, seed int) Tensor {
	t := New(viewDType, s)
	for i := 0; i < t.Size(); i++ {
		if viewDType == types.FP32 || viewDType == types.FP64 {
			t.SetAt(0.5+0.25*float64((i*7+seed*3)%11), i)
		} else {
			t.SetAt(float64(1+(i*7+seed*3)%11), i)
		}
	}
	return t
}

// viewDType is the element type of the tensors the view tests make.
var viewDType = types.FP32

// rowView returns a view of a parent with twice the rows of s, covering the second half of them (a non-zero offset),
// and the parent, which holds sentinels everywhere but the view when fill is false and a copy of src in the view when not nil.
func rowView(s shape.Shape, src types.Tensor) (parent, view Tensor) {
	ps := s.Clone()
	ps[0] *= 2
	parent = New(viewDType, ps)
	for i := 0; i < parent.Size(); i++ {
		parent.SetAt(viewSentinel(), i)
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
	parent = New(viewDType, ps)
	for i := 0; i < parent.Size(); i++ {
		parent.SetAt(viewSentinel(), i)
	}
	last := len(s) - 1
	view = parent.Slice(nil, last, s[last], s[last]).(Tensor)
	return parent, view
}

// eachIndex calls f with every index of a tensor of shape s, in row-major order.
func eachIndex(s shape.Shape, f func(idx []int)) {
	idx := make([]int, len(s))
	for n := s.Size(); n > 0; n-- {
		f(idx)
		for d := len(s) - 1; d >= 0; d-- {
			if idx[d]++; idx[d] < s[d] {
				break
			}
			idx[d] = 0
		}
	}
}

// columnViewOf returns a column view (offset and strides) holding the values of src, of any rank.
func columnViewOf(src types.Tensor) Tensor {
	_, v := columnView(src.Shape())
	eachIndex(src.Shape(), func(idx []int) { v.SetAt(src.At(idx...), idx...) })
	return v
}

// noDstOps return a new tensor and take no destination: only their receiver and operand modes run, and their run
// function copies the result into the dst it is given.
var noDstOps = map[string]bool{}

func close32(a, b float64) bool { return math.Abs(a-b) <= 1e-5*math.Max(1, math.Abs(b)) }

// runRecovered runs f and returns what it panicked with, or nil.
func runRecovered(f func()) (panicked any) {
	defer func() { panicked = recover() }()
	f()
	return nil
}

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
	runViewOps(t, allViewOps())
}

// viewDTypes are the element types TestOpsOnSliceViewsDtypes runs the table with, besides FP32.
var viewDTypes = []types.DataType{types.INT8, types.INT16, types.INT32, types.UINT8, types.FP64}

// TestOpsOnSliceViewsDtypes runs the table with the other element types. An operation that refuses a type on contiguous
// tensors (a panic naming the type) is skipped: a refusal is not a wrong result. One that takes it must get the same
// result from a view; and the operations in anyDTypeOps must take every type.
func TestOpsOnSliceViewsDtypes(t *testing.T) {
	defer deadline(t)()
	for _, dt := range viewDTypes {
		dt := dt
		t.Run(fmt.Sprintf("dtype%d", dt), func(t *testing.T) {
			viewDType = dt
			defer func() { viewDType = types.FP32 }()
			runViewOps(t, allViewOps())
		})
	}
}

// anyDTypeOps are the operations that move or re-describe elements and so take every element type.
var anyDTypeOps = map[string]bool{"Copy": true, "Reshape": true, "Permute": true, "Transpose": true}

func runViewOps(t *testing.T, ops []viewOp) {
	for _, op := range ops {
		op := op
		a, b := filled(op.a, 1), filled(op.b, 2)
		if signedOps[op.name] && viewDType != types.UINT8 {
			for _, x := range []Tensor{a, b} {
				for i := 1; i < x.Size(); i += 2 {
					x.SetAt(-x.At(i), i)
				}
			}
		}
		want := New(viewDType, op.out)
		if r := runRecovered(func() { op.run(a, b, want) }); r != nil {
			if viewDType != types.FP32 && !anyDTypeOps[op.name] {
				t.Logf("%s: refuses %v on contiguous tensors (%v)", op.name, viewDType, r)
				continue
			}
			t.Errorf("%s: the run on contiguous tensors panics: %v", op.name, r)
			continue
		}

		t.Run(op.name+"/dst row view", func(t *testing.T) {
			if noDstOps[op.name] {
				t.Skip("no destination")
			}
			guardView(t, func() {
				parent, dst := rowView(op.out, nil)
				op.run(a, b, dst)
				half := parent.Size() / 2
				for i := 0; i < half; i++ {
					if got := parent.At(i); got != viewSentinel() {
						t.Fatalf("parent[%d] = %v: the first half of the parent was written (want it untouched, %v)", i, got, viewSentinel())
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
			if len(op.out) < 2 || noDstOps[op.name] {
				t.Skip("no destination, or a rank 1 result has no column view")
			}
			guardView(t, func() {
				parent, dst := columnView(op.out)
				op.run(a, b, dst)
				last := len(op.out) - 1
				cols := op.out[last]
				eachIndex(op.out, func(idx []int) {
					left := append([]int(nil), idx...)
					if got := parent.At(left...); got != viewSentinel() {
						t.Fatalf("parent%v = %v: the left columns were written (want them untouched)", left, got)
					}
					right := append([]int(nil), idx...)
					right[last] += cols
					if got := parent.At(right...); !close32(got, want.At(idx...)) {
						t.Fatalf("view%v = %v, want %v", idx, got, want.At(idx...))
					}
				})
			})
		})
		t.Run(op.name+"/receiver row view", func(t *testing.T) {
			guardView(t, func() {
				_, av := rowView(op.a, a)
				got := New(viewDType, op.out)
				op.run(av, b, got)
				for i := 0; i < want.Size(); i++ {
					if !close32(got.At(i), want.At(i)) {
						t.Fatalf("element %d = %v, want %v", i, got.At(i), want.At(i))
					}
				}
			})
		})
		t.Run(op.name+"/receiver column view", func(t *testing.T) {
			guardView(t, func() {
				got := New(viewDType, op.out)
				op.run(columnViewOf(a), b, got)
				for i := 0; i < want.Size(); i++ {
					if !close32(got.At(i), want.At(i)) {
						t.Fatalf("element %d = %v, want %v", i, got.At(i), want.At(i))
					}
				}
			})
		})
		t.Run(op.name+"/operand column view", func(t *testing.T) {
			guardView(t, func() {
				got := New(viewDType, op.out)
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
				got := New(viewDType, op.out)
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

// TestMatMulTransposedViewOperand: an operand that is a transposed view (the inner step is not 1: no leading dimension
// can describe it) multiplies like the same values in a tensor of their own, as a receiver and as an operand, 2D and batched.
func TestMatMulTransposedViewOperand(t *testing.T) {
	defer deadline(t)()
	check := func(name string, got, want types.Tensor) {
		t.Helper()
		if !got.Shape().Equal(want.Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
		}
		for i := 0; i < want.Size(); i++ {
			if !close32(got.At(i), want.At(i)) {
				t.Fatalf("%s: element %d = %v, want %v", name, i, got.At(i), want.At(i))
			}
		}
	}
	// 2D: At is a [2,3] view of a [3,2] tensor
	a, b := filled(shape.NewShape(3, 2), 1), filled(shape.NewShape(3, 4), 2)
	at := a.Permute(nil, []int{1, 0}).(Tensor)
	atCopy := New(types.FP32, at.Shape())
	atCopy.Copy(at)
	check("2D receiver", at.MatMul(nil, b), atCopy.MatMul(nil, b))
	c := filled(shape.NewShape(4, 2), 3)
	ct := c.Permute(nil, []int{1, 0}).(Tensor) // [2,4]
	ctCopy := New(types.FP32, ct.Shape())
	ctCopy.Copy(ct)
	d := filled(shape.NewShape(3, 2), 4)
	check("2D operand", d.MatMul(nil, ct), d.MatMul(nil, ctCopy))
	// batched: [2,3,2] permuted to [2,2,3] on the last two dimensions
	p := filled(shape.NewShape(2, 3, 2), 5)
	pt := p.Permute(nil, []int{0, 2, 1}).(Tensor)
	ptCopy := New(types.FP32, pt.Shape())
	ptCopy.Copy(pt)
	q := filled(shape.NewShape(2, 3, 4), 6)
	check("batched receiver", pt.MatMul(nil, q), ptCopy.MatMul(nil, q))
}

// TestMatMulTransposedHandComputed: the golden file once pinned MatMulTransposed ignoring the strides of its operands
// and of its destination. With A the buffer [1 2 3 4] seen with strides [1 2] (that is, [[1 3] [2 4]]), B = [[5 6] [7 8]]:
//
//	A·B = [[1*5+3*7, 1*6+3*8], [2*5+4*7, 2*6+4*8]] = [[26 30] [38 44]]   (ignoring the strides it was [[19 22] [43 50]])
//
// and a destination that is the buffer of 4 seen with strides [1 2] holds C[i][j] at buffer[i + 2*j].
func TestMatMulTransposedHandComputed(t *testing.T) {
	defer deadline(t)()
	a := Tensor{shape: shape.NewShape(2, 2), data: []float32{1, 2, 3, 4}, strides: []int{1, 2}}
	b := FromFloat32(shape.NewShape(2, 2), []float32{5, 6, 7, 8})
	got := a.MatMulTransposed(nil, b, false, false)
	for i, want := range []float64{26, 30, 38, 44} {
		if got.At(i/2, i%2) != want {
			t.Errorf("A with strides: C[%d][%d] = %v, want %v", i/2, i%2, got.At(i/2, i%2), want)
		}
	}
	bs := Tensor{shape: shape.NewShape(2, 2), data: []float32{5, 7, 6, 8}, strides: []int{1, 2}} // [[5 6] [7 8]]
	c := FromFloat32(shape.NewShape(2, 2), []float32{1, 2, 3, 4}).MatMulTransposed(nil, bs, false, false)
	// [[1 2] [3 4]] · [[5 6] [7 8]] = [[19 22] [43 50]]
	for i, want := range []float64{19, 22, 43, 50} {
		if c.At(i/2, i%2) != want {
			t.Errorf("B with strides: C[%d][%d] = %v, want %v", i/2, i%2, c.At(i/2, i%2), want)
		}
	}
	buf := make([]float32, 4)
	dst := Tensor{shape: shape.NewShape(2, 2), data: buf, strides: []int{1, 2}}
	FromFloat32(shape.NewShape(2, 2), []float32{1, 2, 3, 4}).MatMulTransposed(dst, b, false, false)
	for i, want := range []float32{19, 43, 22, 50} {
		if buf[i] != want {
			t.Errorf("strided dst: buffer[%d] = %v, want %v", i, buf[i], want)
		}
	}
}

// TestMatMulTransposedStridedOperands: every transposition, with a transposed-layout view as A, as B and as dst, 2D and
// batched, equals the product of contiguous copies of the same values.
func TestMatMulTransposedStridedOperands(t *testing.T) {
	defer deadline(t)()
	copyOf := func(x Tensor) Tensor {
		c := New(types.FP32, x.Shape())
		c.Copy(x)
		return c
	}
	same := func(name string, got, want types.Tensor) {
		t.Helper()
		if !got.Shape().Equal(want.Shape()) {
			t.Fatalf("%s: shape %v, want %v", name, got.Shape(), want.Shape())
		}
		eachIndex(want.Shape(), func(idx []int) {
			if !close32(got.At(idx...), want.At(idx...)) {
				t.Fatalf("%s: element %v = %v, want %v", name, idx, got.At(idx...), want.At(idx...))
			}
		})
	}
	for _, c := range []struct {
		name   string
		ta, tb bool
	}{{"NN", false, false}, {"NT", false, true}, {"TN", true, false}, {"TT", true, true}} {
		for _, batch := range [][]int{nil, {2}} {
			ash, bsh := append(append([]int{}, batch...), 3, 4), append(append([]int{}, batch...), 4, 5)
			if c.ta {
				ash[len(ash)-1], ash[len(ash)-2] = ash[len(ash)-2], ash[len(ash)-1]
			}
			if c.tb {
				bsh[len(bsh)-1], bsh[len(bsh)-2] = bsh[len(bsh)-2], bsh[len(bsh)-1]
			}
			a, b := filled(shape.NewShape(ash...), 1), filled(shape.NewShape(bsh...), 2)
			want := a.MatMulTransposed(nil, b, c.ta, c.tb)
			r := len(ash)
			perm := make([]int, r)
			for i := range perm {
				perm[i] = i
			}
			perm[r-1], perm[r-2] = perm[r-2], perm[r-1]
			// the same values as a transposed view of the swapped-layout tensor
			at := filled(shape.NewShape(swapLast(ash)...), 3).Permute(nil, perm).(Tensor)
			bt := filled(shape.NewShape(swapLast(bsh)...), 4).Permute(nil, perm).(Tensor)
			name := fmt.Sprintf("%s batch %v", c.name, batch)
			same(name+" A as a transposed view", at.MatMulTransposed(nil, copyOf(bt), c.ta, c.tb), copyOf(at).MatMulTransposed(nil, copyOf(bt), c.ta, c.tb))
			same(name+" B as a transposed view", copyOf(at).MatMulTransposed(nil, bt, c.ta, c.tb), copyOf(at).MatMulTransposed(nil, copyOf(bt), c.ta, c.tb))
			if len(batch) == 0 {
				parent, view := columnView(want.Shape())
				a.MatMulTransposed(view, b, c.ta, c.tb)
				for r := 0; r < want.Shape()[0]; r++ {
					for col := 0; col < want.Shape()[1]; col++ {
						if got := parent.At(r, want.Shape()[1]+col); !close32(got, want.At(r, col)) {
							t.Fatalf("%s dst column view [%d,%d] = %v, want %v", name, r, col, got, want.At(r, col))
						}
					}
				}
			}
		}
	}
}

// swapLast returns the shape with its last two dimensions swapped.
func swapLast(s []int) []int {
	o := append([]int{}, s...)
	o[len(o)-1], o[len(o)-2] = o[len(o)-2], o[len(o)-1]
	return o
}
