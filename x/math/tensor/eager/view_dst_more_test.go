package eager

import (
	"fmt"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
	"testing"
)

// moreViewOps are the rows of TestOpsOnSliceViews for the comparisons, Where, BroadcastTo, the dropout passes, the
// reductions by their other names, the scalar results (Dot, Tensordot, Norm), MatVecMulTransposed, and Reshape,
// Permute and Transpose, which also run for every element type (TestOpsOnSliceViewsDtypes).
func moreViewOps() []viewOp {
	sh := shape.NewShape
	e, m := sh(2, 4), sh(3, 4)
	cmp := func(name string, f func(a, b, dst types.Tensor) types.Tensor) viewOp { return viewOp{name, e, e, e, f} }
	// a scalar result is written to the first element of dst: only the receiver and operand modes run
	scalar := func(dst types.Tensor, v float64) types.Tensor {
		dst.SetAt(v, 0)
		return dst
	}
	// the first column of a rank 2 tensor, as a strided vector
	firstColumn := func(x types.Tensor) types.Tensor {
		v := x.(Tensor)
		return Tensor{shape: sh(v.shape[0]), data: v.data, strides: []int{v.Strides(nil)[0]}, offset: v.offset}.withView()
	}
	into := func(dst, result types.Tensor) types.Tensor { return dst.Copy(result) }
	saved := viewDType
	viewDType = types.FP32 // constants of the rows, made once whatever the type under test is
	cond := filled(e, 3).GreaterScalar(nil, 1.5)
	other := filled(e, 5)
	viewDType = saved
	ops := []viewOp{
		cmp("LessEqual", func(a, b, dst types.Tensor) types.Tensor { return a.LessEqual(dst, b) }),
		cmp("GreaterEqual", func(a, b, dst types.Tensor) types.Tensor { return a.GreaterEqual(dst, b) }),
		cmp("NotEqual", func(a, b, dst types.Tensor) types.Tensor { return a.NotEqual(dst, b) }),
		cmp("EqualScalar", func(a, b, dst types.Tensor) types.Tensor { return a.EqualScalar(dst, 1.5) }),
		cmp("NotEqualScalar", func(a, b, dst types.Tensor) types.Tensor { return a.NotEqualScalar(dst, 1.5) }),
		cmp("LessScalar", func(a, b, dst types.Tensor) types.Tensor { return a.LessScalar(dst, 1.5) }),
		cmp("LessEqualScalar", func(a, b, dst types.Tensor) types.Tensor { return a.LessEqualScalar(dst, 1.5) }),
		cmp("GreaterEqualScalar", func(a, b, dst types.Tensor) types.Tensor { return a.GreaterEqualScalar(dst, 1.5) }),
		cmp("Where", func(a, b, dst types.Tensor) types.Tensor { return a.Where(dst, cond, a, b) }),
		cmp("Where condition", func(a, b, dst types.Tensor) types.Tensor { return a.Where(dst, b, a, other) }),
		cmp("FillFunc", func(a, b, dst types.Tensor) types.Tensor {
			return a.(Tensor).FillFunc(dst, func() float64 { return 3 })
		}),
		cmp("DropoutForward", func(a, b, dst types.Tensor) types.Tensor { return a.DropoutForward(dst, b) }),
		cmp("DropoutBackward", func(a, b, dst types.Tensor) types.Tensor { return a.DropoutBackward(dst, a, b) }),
		{"BroadcastTo", sh(1, 4), sh(1), e, func(a, b, dst types.Tensor) types.Tensor { return a.BroadcastTo(dst, e) }},
		{"ReduceSum dim 0", m, sh(1), sh(4), func(a, b, dst types.Tensor) types.Tensor { return a.ReduceSum(dst, []int{0}) }},
		{"ReduceMean dim 1", m, sh(1), sh(3), func(a, b, dst types.Tensor) types.Tensor { return a.ReduceMean(dst, []int{1}) }},
		{"ReduceMax dim 0", m, sh(1), sh(4), func(a, b, dst types.Tensor) types.Tensor { return a.ReduceMax(dst, []int{0}) }},
		{"ReduceMin dim 1", m, sh(1), sh(3), func(a, b, dst types.Tensor) types.Tensor { return a.ReduceMin(dst, []int{1}) }},

		{"Dot of matrices (Frobenius)", m, m, sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, a.Dot(b)) }},
		{"Tensordot of matrices", m, m, sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, a.Tensordot(b)) }},
		{"Dot of strided vectors", sh(4, 3), sh(4, 3), sh(1), func(a, b, dst types.Tensor) types.Tensor {
			return scalar(dst, firstColumn(a).Dot(firstColumn(b)))
		}},
		{"Dot of vectors", sh(6), sh(6), sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, a.Dot(b)) }},
		{"Norm L1 of a matrix", m, sh(1), sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, a.Norm(0)) }},
		{"Norm L2 of a matrix", m, sh(1), sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, a.Norm(1)) }},
		{"Norm Frobenius of a matrix", m, sh(1), sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, a.Norm(2)) }},
		{"Norm L1 of a strided vector", sh(4, 3), sh(1), sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, firstColumn(a).Norm(0)) }},
		{"Norm L2 of a strided vector", sh(4, 3), sh(1), sh(1), func(a, b, dst types.Tensor) types.Tensor { return scalar(dst, firstColumn(a).Norm(1)) }},
		{"MatVecMulTransposed", sh(3, 4), sh(3), sh(4), func(a, b, dst types.Tensor) types.Tensor { return a.MatVecMulTransposed(dst, a, b, 1, 0) }},
		{"MatVecMulTransposed strided vector", sh(3, 4), sh(3, 2), sh(4), func(a, b, dst types.Tensor) types.Tensor {
			return a.MatVecMulTransposed(dst, a, firstColumn(b), 1, 0)
		}},

		{"Reshape into dst", e, sh(1), sh(4, 2), func(a, b, dst types.Tensor) types.Tensor { return a.Reshape(dst, sh(4, 2)) }},
		{"Reshape view", e, sh(1), sh(4, 2), func(a, b, dst types.Tensor) types.Tensor { return into(dst, a.Reshape(nil, sh(4, 2))) }},
		{"Reshape view, rank 1", e, sh(1), sh(8), func(a, b, dst types.Tensor) types.Tensor { return into(dst, a.Reshape(nil, sh(8))) }},
		{"Reshape view, rank 3", e, sh(1), sh(2, 2, 2), func(a, b, dst types.Tensor) types.Tensor { return into(dst, a.Reshape(nil, sh(2, 2, 2))) }},
		{"Permute into dst", e, sh(1), sh(4, 2), func(a, b, dst types.Tensor) types.Tensor { return a.Permute(dst, []int{1, 0}) }},
		{"Permute view", e, sh(1), sh(4, 2), func(a, b, dst types.Tensor) types.Tensor { return into(dst, a.Permute(nil, []int{1, 0})) }},
		{"Transpose into dst", e, sh(1), sh(4, 2), func(a, b, dst types.Tensor) types.Tensor { return a.Transpose(dst, nil) }},
		{"Transpose view", e, sh(1), sh(4, 2), func(a, b, dst types.Tensor) types.Tensor { return into(dst, a.Transpose(nil, nil)) }},
	}
	for _, name := range []string{"Dot of matrices (Frobenius)", "Tensordot of matrices", "Dot of strided vectors", "Dot of vectors",
		"Norm L1 of a matrix", "Norm L2 of a matrix", "Norm Frobenius of a matrix", "Norm L1 of a strided vector", "Norm L2 of a strided vector",
		"Reshape view", "Reshape view, rank 1", "Reshape view, rank 3", "Permute view", "Transpose view"} {
		noDstOps[name] = true
	}
	for _, name := range []string{"Reshape into dst", "Reshape view", "Reshape view, rank 1", "Reshape view, rank 3", "Permute into dst", "Permute view", "Transpose into dst", "Transpose view"} {
		anyDTypeOps[name] = true
	}
	return ops
}

// allViewOps is the whole table.
func allViewOps() []viewOp {
	return append(append(append(viewOps(), layerViewOps()...), moreViewOps()...), viewGapOps()...)
}

// TestStridedDstOfWrongShapePanicsLikeContiguous: a destination of the wrong shape is refused with the method's own message
// whether the destination is contiguous or strided; a strided one must not get the message of a helper copy.
func TestStridedDstOfWrongShapePanicsLikeContiguous(t *testing.T) {
	defer deadline(t)()
	for _, op := range allViewOps() {
		if noDstOps[op.name] || len(op.out) < 2 {
			continue
		}
		a, b := filled(op.a, 1), filled(op.b, 2)
		wrong := op.out.Clone()
		wrong[len(wrong)-1]++
		want := runRecovered(func() { op.run(a, b, New(types.FP32, wrong)) })
		if want == nil {
			continue // the operation takes a destination of that shape
		}
		_, view := columnView(wrong)
		got := runRecovered(func() { op.run(a, b, view) })
		if fmt.Sprint(got) != fmt.Sprint(want) {
			t.Errorf("%s: a strided destination of shape %v panics with %q, a contiguous one with %q", op.name, wrong, got, want)
		}
	}
}

// TestReshapeSharesStorageWhenItCan: a contiguous tensor (an offset view of rows included) and a strided tensor reshaped
// to its own shape are reshaped as views of the same data; any other strided tensor is copied, with its elements in order.
func TestReshapeSharesStorageWhenItCan(t *testing.T) {
	defer deadline(t)()
	for _, dt := range []types.DataType{types.FP32, types.INT8, types.UINT8} {
		viewDType = dt
		a := filled(shape.NewShape(2, 4), 1)
		_, rows := rowView(a.Shape(), a)
		_, cols := columnView(a.Shape())
		eachIndex(a.Shape(), func(idx []int) { cols.SetAt(a.At(idx...), idx...) })
		for _, c := range []struct {
			name   string
			x      Tensor
			to     shape.Shape
			shares bool
		}{
			{"contiguous", a, shape.NewShape(4, 2), true},
			{"rows of a larger tensor", rows, shape.NewShape(8), true},
			{"columns of a larger tensor, same shape", cols, shape.NewShape(2, 4), true},
			{"columns of a larger tensor, other shape", cols, shape.NewShape(4, 2), false},
			{"columns of a larger tensor, other rank", cols, shape.NewShape(8), false},
		} {
			got := c.x.Reshape(nil, c.to).(Tensor)
			if shares := got.ID() == c.x.ID(); c.shares && !shares {
				t.Errorf("%v %s: copied, want a view of the same data", dt, c.name)
			} else if !c.shares && shares {
				t.Errorf("%v %s: a view, but its strides cannot describe the new shape", dt, c.name)
			}
			var want, have []float64
			eachIndex(c.x.Shape(), func(idx []int) { want = append(want, c.x.At(idx...)) })
			eachIndex(got.Shape(), func(idx []int) { have = append(have, got.At(idx...)) })
			if fmt.Sprint(have) != fmt.Sprint(want) {
				t.Fatalf("%v %s: elements %v, want %v", dt, c.name, have, want)
			}
		}
	}
	viewDType = types.FP32
}

// TestMatVecMulTransposedIntoStridedVector: the result vector may be a column of a larger matrix, with beta adding to it.
func TestMatVecMulTransposedIntoStridedVector(t *testing.T) {
	defer deadline(t)()
	m, x := filled(shape.NewShape(3, 4), 1), filled(shape.NewShape(3), 2)
	for _, beta := range []float64{0, 0.5} {
		want := filled(shape.NewShape(4), 3)
		m.MatVecMulTransposed(want, m, x, 2, beta)
		parent := New(types.FP32, shape.NewShape(4, 2))
		for i := 0; i < 4; i++ {
			parent.SetAt(viewSentinel(), i, 0)
			parent.SetAt(filled(shape.NewShape(4), 3).At(i), i, 1)
		}
		dst := parent.Slice(nil, 1, 1, 1).(Tensor) // the right column: strides [2 1], one column wide
		col := Tensor{shape: shape.NewShape(4), data: dst.data, strides: []int{2}, offset: dst.offset}.withView()
		m.MatVecMulTransposed(col, m, x, 2, beta)
		for i := 0; i < 4; i++ {
			if got := parent.At(i, 1); !close32(got, want.At(i)) {
				t.Errorf("beta %v: result[%d] = %v, want %v", beta, i, got, want.At(i))
			}
			if got := parent.At(i, 0); got != viewSentinel() {
				t.Errorf("beta %v: the neighbouring column [%d] = %v: written", beta, i, got)
			}
		}
	}
}
