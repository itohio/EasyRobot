package eager

import (
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// permutedViewRef builds a rank-4 tensor of shape base and its Permute(perm) view, plus the float64 values of the view
// in row-major order (view[i0,i1,i2,i3] = base[j] with j[perm[d]] = i_d).
func permutedViewRef(r *rand.Rand, base, perm []int, lo, hi float64) (view Tensor, viewShape []int, want []float64, data []float32) {
	n := 1
	for _, s := range base {
		n *= s
	}
	data = make([]float32, n)
	for i := range data {
		data[i] = float32(lo + (hi-lo)*r.Float64())
	}
	baseT := FromFloat32(shape.NewShape(base...), data)
	view = baseT.Permute(nil, perm).(Tensor)

	baseStrides := make([]int, len(base))
	st := 1
	for i := len(base) - 1; i >= 0; i-- {
		baseStrides[i] = st
		st *= base[i]
	}
	viewShape = make([]int, len(base))
	for d, p := range perm {
		viewShape[d] = base[p]
	}
	idx := make([]int, len(base))
	for k := 0; k < n; k++ {
		off := 0
		for d, i := range idx {
			off += i * baseStrides[perm[d]]
		}
		want = append(want, float64(data[off]))
		for d := len(idx) - 1; d >= 0; d-- {
			if idx[d]++; idx[d] < viewShape[d] {
				break
			}
			idx[d] = 0
		}
	}
	return view, viewShape, want, data
}

var permutedViewPerms = [][]int{{1, 0, 2, 3}, {0, 1, 3, 2}, {3, 2, 1, 0}, {2, 3, 0, 1}, {0, 2, 1, 3}, {1, 2, 3, 0}}

// Element-wise ops on a permuted (non-contiguous) rank-4 view must equal the op applied to each element of the view.
func TestElementwiseOnPermutedViewsMatchesFloat64Reference(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(3))
	base := []int{2, 3, 4, 3}
	ops := []struct {
		name   string
		lo, hi float64
		f      func(float64) float64
		apply  func(v Tensor, dst types.Tensor) types.Tensor
	}{
		{"Square", -3, 3, func(x float64) float64 { return x * x }, func(v Tensor, d types.Tensor) types.Tensor { return v.Square(d) }},
		{"Exp", -3, 3, math.Exp, func(v Tensor, d types.Tensor) types.Tensor { return v.Exp(d) }},
		{"Pow 3", -2, 2, func(x float64) float64 { return x * x * x }, func(v Tensor, d types.Tensor) types.Tensor { return v.Pow(d, 3) }},
		{"Abs", -3, 3, math.Abs, func(v Tensor, d types.Tensor) types.Tensor { return v.Abs(d) }},
		{"Sin", -3, 3, math.Sin, func(v Tensor, d types.Tensor) types.Tensor { return v.Sin(d) }},
		{"Cos", -3, 3, math.Cos, func(v Tensor, d types.Tensor) types.Tensor { return v.Cos(d) }},
		{"Softplus", -3, 3, func(x float64) float64 { return math.Log1p(math.Exp(x)) }, func(v Tensor, d types.Tensor) types.Tensor { return v.Softplus(d) }},
		{"AddScalar 2", -3, 3, func(x float64) float64 { return x + 2 }, func(v Tensor, d types.Tensor) types.Tensor { return v.AddScalar(d, 2) }},
	}
	for _, op := range ops {
		for _, perm := range permutedViewPerms {
			// into a dense destination
			view, vs, want, _ := permutedViewRef(r, base, perm, op.lo, op.hi)
			got := op.apply(view, New(types.FP32, shape.NewShape(vs...)))
			assertAgainst(t, op.name+" into a dense dst, perm "+sprintPerm(perm), got, want, op.f)
			// in place (dst nil): the view's own elements are replaced
			view, _, want, _ = permutedViewRef(r, base, perm, op.lo, op.hi)
			got = op.apply(view, nil)
			assertAgainst(t, op.name+" in place, perm "+sprintPerm(perm), got, want, op.f)
		}
	}
}

func TestBinaryOnPermutedViewsMatchesFloat64Reference(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(5))
	base := []int{2, 3, 4, 3}
	ops := []struct {
		name  string
		f     func(a, b float64) float64
		apply func(a, b Tensor, dst types.Tensor) types.Tensor
	}{
		{"Add", func(a, b float64) float64 { return a + b }, func(a, b Tensor, d types.Tensor) types.Tensor { return a.Add(d, b) }},
		{"Subtract", func(a, b float64) float64 { return a - b }, func(a, b Tensor, d types.Tensor) types.Tensor { return a.Subtract(d, b) }},
		{"Multiply", func(a, b float64) float64 { return a * b }, func(a, b Tensor, d types.Tensor) types.Tensor { return a.Multiply(d, b) }},
		{"Divide", func(a, b float64) float64 { return a / b }, func(a, b Tensor, d types.Tensor) types.Tensor { return a.Divide(d, b) }},
	}
	for _, op := range ops {
		for _, perm := range permutedViewPerms {
			a, vs, wa, _ := permutedViewRef(r, base, perm, 1, 3)
			b, _, wb, _ := permutedViewRef(r, base, perm, 1, 3)
			got := op.apply(a, b, New(types.FP32, shape.NewShape(vs...)))
			want := make([]float64, len(wa))
			for i := range want {
				want[i] = op.f(wa[i], wb[i])
			}
			assertAgainst(t, op.name+" of two permuted views, perm "+sprintPerm(perm), got, want, func(x float64) float64 { return x })
		}
	}
}

func sprintPerm(p []int) string {
	s := ""
	for _, v := range p {
		s += string(rune('0' + v))
	}
	return s
}

// assertAgainst compares the row-major elements of got with f applied to each of in (relative error 1e-5).
func assertAgainst(t *testing.T, name string, got types.Tensor, in []float64, f func(float64) float64) {
	t.Helper()
	if got.Size() != len(in) {
		t.Errorf("%s: size %d, want %d", name, got.Size(), len(in))
		return
	}
	shp := got.Shape().ToSlice()
	idx := make([]int, len(shp))
	for k := range in {
		g := got.(Tensor).At(idx...)
		w := f(in[k])
		if math.Abs(g-w) > 1e-5*(1+math.Abs(w)) {
			t.Errorf("%s: element %v = %v, want %v", name, idx, g, w)
			return
		}
		for d := len(idx) - 1; d >= 0; d-- {
			if idx[d]++; idx[d] < shp[d] {
				break
			}
			idx[d] = 0
		}
	}
}
