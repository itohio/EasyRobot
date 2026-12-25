package st

import (
	"math/rand"
	"slices"
	"testing"
	"time"
)

// deadline fails the whole run if the calling test is still going after 20 s; call it as `defer deadline(t)()`.
func deadline(t *testing.T) func() {
	timer := time.AfterFunc(20*time.Second, func() { panic(t.Name() + ": did not finish within 20s") })
	return func() { timer.Stop() }
}

// view is a strided window onto a dense row-major buffer: the buffer holds a tensor of shape base, and the view is that
// tensor with its axes permuted by perm.
type view struct {
	buf     []float32
	shape   []int
	strides []int
}

func newView(r *rand.Rand, base, perm []int) view {
	n := 1
	for _, s := range base {
		n *= s
	}
	buf := make([]float32, n)
	for i := range buf {
		buf[i] = float32(r.Intn(19) - 9)
	}
	baseStrides := make([]int, len(base))
	st := 1
	for i := len(base) - 1; i >= 0; i-- {
		baseStrides[i] = st
		st *= base[i]
	}
	v := view{buf: buf, shape: make([]int, len(base)), strides: make([]int, len(base))}
	for i, p := range perm {
		v.shape[i] = base[p]
		v.strides[i] = baseStrides[p]
	}
	return v
}

// offsets calls f with the buffer offset of every element of the view in row-major index order.
func (v view) offsets(f func(k, off int)) {
	idx := make([]int, len(v.shape))
	n := 1
	for _, s := range v.shape {
		n *= s
	}
	for k := 0; k < n; k++ {
		off := 0
		for d, i := range idx {
			off += i * v.strides[d]
		}
		f(k, off)
		for d := len(idx) - 1; d >= 0; d-- {
			if idx[d]++; idx[d] < v.shape[d] {
				break
			}
			idx[d] = 0
		}
	}
}

func (v view) elems() []float32 {
	var out []float32
	v.offsets(func(_, off int) { out = append(out, v.buf[off]) })
	return out
}

// zeroLike returns a zero-filled view with the same shape and strides as v but its own buffer.
func (v view) zeroLike() view {
	return view{buf: make([]float32, len(v.buf)), shape: v.shape, strides: v.strides}
}

// permutations of the axes of base that make rank >= 2 views, including identity (dense) and ones whose last stride is not 1.
func permutations(r *rand.Rand, rank int) [][]int {
	var out [][]int
	var rec func(p []int, used []bool)
	rec = func(p []int, used []bool) {
		if len(p) == rank {
			out = append(out, slices.Clone(p))
			return
		}
		for i := 0; i < rank; i++ {
			if !used[i] {
				used[i] = true
				rec(append(p, i), used)
				used[i] = false
			}
		}
	}
	rec(nil, make([]bool, rank))
	r.Shuffle(len(out), func(i, j int) { out[i], out[j] = out[j], out[i] })
	return out
}

type strideCase struct {
	name        string
	base        []int
	dstPerm     []int // destination layout: the view the result is written through
	argPerm     []int // layout of every operand
	scalarValue float32
}

func strideCases(r *rand.Rand) []strideCase {
	var cs []strideCase
	for rank := 2; rank <= 4; rank++ {
		base := make([]int, rank)
		for i := range base {
			base[i] = 2 + r.Intn(3)
		}
		perms := permutations(r, rank)
		if len(perms) > 12 {
			perms = perms[:12]
		}
		for _, dp := range perms[:min(3, len(perms))] {
			for _, ap := range perms {
				cs = append(cs, strideCase{name: "rank " + string(rune('0'+rank)), base: base, dstPerm: dp, argPerm: ap, scalarValue: float32(r.Intn(5) + 1)})
			}
		}
	}
	return cs
}

// dstView makes a destination view whose shape equals the operands' shape when permuted by perm, over its own buffer.
func dstView(r *rand.Rand, base, dstPerm, argPerm []int) view {
	// The destination is laid out as the operand shape permuted by a layout permutation: take a tensor of the operand
	// shape and permute its axes by dstPerm, then check the shapes agree by building the base for it.
	argShape := make([]int, len(base))
	for i, p := range argPerm {
		argShape[i] = base[p]
	}
	// Choose dst base so that dst.shape == argShape: dst.shape[i] == dstBase[dstPerm[i]].
	dstBase := make([]int, len(base))
	for i, p := range dstPerm {
		dstBase[p] = argShape[i]
	}
	return newView(r, dstBase, dstPerm)
}

func TestElemApplyStridedOnPermutedViews(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(1))
	for _, c := range strideCases(r) {
		mk := func() view { return newView(r, c.base, c.argPerm) }
		a, b, cond := mk(), mk(), mk()
		for i := range cond.buf {
			cond.buf[i] = float32(r.Intn(2))
		}
		n := len(a.elems())
		type variant struct {
			name string
			run  func(dst view)
			want []float32
		}
		wantOf := func(f func(i int) float32) []float32 {
			w := make([]float32, n)
			for i := range w {
				w[i] = f(i)
			}
			return w
		}
		ae, be, ce := a.elems(), b.elems(), cond.elems()
		sv := c.scalarValue
		vs := []variant{
			{"ElemApplyUnaryStrided", func(d view) {
				ElemApplyUnaryStrided(d.buf, a.buf, a.shape, d.strides, a.strides, func(x float32) float32 { return x*x + 1 })
			}, wantOf(func(i int) float32 { return ae[i]*ae[i] + 1 })},
			{"ElemApplyBinaryStrided", func(d view) {
				ElemApplyBinaryStrided(d.buf, a.buf, b.buf, a.shape, d.strides, a.strides, b.strides, func(x, y float32) float32 { return x - 2*y })
			}, wantOf(func(i int) float32 { return ae[i] - 2*be[i] })},
			{"ElemApplyTernaryStrided", func(d view) {
				ElemApplyTernaryStrided(d.buf, cond.buf, a.buf, b.buf, a.shape, d.strides, cond.strides, a.strides, b.strides, func(c, x, y float32) float32 {
					if c != 0 {
						return x
					}
					return y
				})
			}, wantOf(func(i int) float32 {
				if ce[i] != 0 {
					return ae[i]
				}
				return be[i]
			})},
			{"ElemApplyUnaryScalarStrided", func(d view) {
				ElemApplyUnaryScalarStrided(d.buf, a.buf, sv, a.shape, d.strides, a.strides, func(x, s float32) float32 { return x*s + 1 })
			}, wantOf(func(i int) float32 { return ae[i]*sv + 1 })},
			{"ElemApplyBinaryScalarStrided", func(d view) {
				ElemApplyBinaryScalarStrided(d.buf, a.buf, sv, a.shape, d.strides, a.strides, func(x, s float32) float32 { return x - s })
			}, wantOf(func(i int) float32 { return ae[i] - sv })},
			{"ElemApplyTernaryScalarStrided", func(d view) {
				ElemApplyTernaryScalarStrided(d.buf, cond.buf, a.buf, sv, a.shape, d.strides, cond.strides, a.strides, func(c, x, s float32) float32 {
					if c != 0 {
						return x
					}
					return s
				})
			}, wantOf(func(i int) float32 {
				if ce[i] != 0 {
					return ae[i]
				}
				return sv
			})},
		}
		for _, v := range vs {
			d := dstView(r, c.base, c.dstPerm, c.argPerm)
			v.run(d)
			if got := d.elems(); !slices.Equal(got, v.want) {
				t.Errorf("%s: %s, base %v dst perm %v operand perm %v (strides dst %v operand %v): got %v, want %v",
					v.name, c.name, c.base, c.dstPerm, c.argPerm, d.strides, a.strides, got, v.want)
			}
		}
	}
}

// A transposed 2x3 view (strides [1 3]) of a dense 2x3 buffer, in place and into a dense destination.
func TestElemApplyUnaryStridedTransposedViewRepro(t *testing.T) {
	defer deadline(t)()
	src := []float32{1, 2, 3, 4, 5, 6}
	sq := func(x float32) float32 { return x * x }

	dst := make([]float32, 6)
	ElemApplyUnaryStrided(dst, src, []int{3, 2}, []int{1, 3}, []int{1, 3}, sq)
	if want := []float32{1, 4, 9, 16, 25, 36}; !slices.Equal(dst, want) {
		t.Errorf("both transposed: got %v, want %v", dst, want)
	}

	dst = make([]float32, 6)
	ElemApplyUnaryStrided(dst, src, []int{3, 2}, []int{2, 1}, []int{1, 3}, sq)
	if want := []float32{1, 16, 4, 25, 9, 36}; !slices.Equal(dst, want) {
		t.Errorf("transposed source into a dense destination: got %v, want %v", dst, want)
	}
}
