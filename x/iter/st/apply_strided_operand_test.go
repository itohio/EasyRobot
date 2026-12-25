package st

import (
	"math/rand"
	"slices"
	"testing"
)

// layoutOf returns a view of shape sh over its own random buffer: dense row-major, or (odd) the axes-reversed view of a
// dense tensor, whose last-dimension stride is not 1.
func layoutOf(r *rand.Rand, sh []int, odd bool) view {
	perm := make([]int, len(sh))
	base := slices.Clone(sh)
	for i := range perm {
		perm[i] = i
	}
	if odd {
		slices.Reverse(perm)
		slices.Reverse(base)
	}
	return newView(r, base, perm)
}

// Each operand of every *Strided function must be checked for its own column stride: with exactly one operand (the
// destination included) laid out as a transposed view and all the others dense, the result must still match the
// reference. A check that is missing for one operand lets the matrix routine walk that operand with column stride 1.
func TestElemApplyStridedOneOperandNonUnitColumn(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(9))
	for _, sh := range [][]int{{3, 4}, {4, 3}, {2, 3, 4}, {2, 2, 3, 2}} {
		n := 1
		for _, s := range sh {
			n *= s
		}
		for odd := 0; odd < 5; odd++ { // position of the odd operand: 0 = dst, 1.. = operands in argument order
			sv := float32(3)
			mk := func(pos int) view { return layoutOf(r, sh, pos == odd) }
			variants := []struct {
				name     string
				operands int
				run      func(d view, o []view)
				want     func(o [][]float32, i int) float32
			}{
				{"ElemApplyUnaryStrided", 1, func(d view, o []view) {
					ElemApplyUnaryStrided(d.buf, o[0].buf, sh, d.strides, o[0].strides, func(x float32) float32 { return x*x + 1 })
				}, func(o [][]float32, i int) float32 { return o[0][i]*o[0][i] + 1 }},
				{"ElemApplyBinaryStrided", 2, func(d view, o []view) {
					ElemApplyBinaryStrided(d.buf, o[0].buf, o[1].buf, sh, d.strides, o[0].strides, o[1].strides, func(x, y float32) float32 { return x - 2*y })
				}, func(o [][]float32, i int) float32 { return o[0][i] - 2*o[1][i] }},
				{"ElemApplyTernaryStrided", 3, func(d view, o []view) {
					ElemApplyTernaryStrided(d.buf, o[0].buf, o[1].buf, o[2].buf, sh, d.strides, o[0].strides, o[1].strides, o[2].strides, func(c, x, y float32) float32 {
						if c != 0 {
							return x
						}
						return y
					})
				}, func(o [][]float32, i int) float32 {
					if o[0][i] != 0 {
						return o[1][i]
					}
					return o[2][i]
				}},
				{"ElemApplyUnaryScalarStrided", 1, func(d view, o []view) {
					ElemApplyUnaryScalarStrided(d.buf, o[0].buf, sv, sh, d.strides, o[0].strides, func(x, s float32) float32 { return x*s + 1 })
				}, func(o [][]float32, i int) float32 { return o[0][i]*sv + 1 }},
				{"ElemApplyBinaryScalarStrided", 1, func(d view, o []view) {
					ElemApplyBinaryScalarStrided(d.buf, o[0].buf, sv, sh, d.strides, o[0].strides, func(x, s float32) float32 { return x - s })
				}, func(o [][]float32, i int) float32 { return o[0][i] - sv }},
				{"ElemApplyTernaryScalarStrided", 2, func(d view, o []view) {
					ElemApplyTernaryScalarStrided(d.buf, o[0].buf, o[1].buf, sv, sh, d.strides, o[0].strides, o[1].strides, func(c, x, s float32) float32 {
						if c != 0 {
							return x
						}
						return s
					})
				}, func(o [][]float32, i int) float32 {
					if o[0][i] != 0 {
						return o[1][i]
					}
					return sv
				}},
			}
			for _, v := range variants {
				if odd > v.operands { // no such operand position for this variant
					continue
				}
				ops := make([]view, v.operands)
				elems := make([][]float32, v.operands)
				for k := range ops {
					ops[k] = mk(k + 1)
					if v.name == "ElemApplyTernaryStrided" || v.name == "ElemApplyTernaryScalarStrided" {
						if k == 0 { // the condition operand: 0 or 1
							for i := range ops[k].buf {
								ops[k].buf[i] = float32(r.Intn(2))
							}
						}
					}
					elems[k] = ops[k].elems()
				}
				dst := mk(0)
				v.run(dst, ops)
				want := make([]float32, n)
				for i := range want {
					want[i] = v.want(elems, i)
				}
				if got := dst.elems(); !slices.Equal(got, want) {
					t.Errorf("%s: shape %v, operand %d (0 = dst) is the transposed one: got %v, want %v", v.name, sh, odd, got, want)
				}
			}
		}
	}
}
