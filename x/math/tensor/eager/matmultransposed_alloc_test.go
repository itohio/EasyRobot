package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// TestMatMulTransposedAllocations pins the allocations of one call. Before MatMulTransposed was split they were
// 9, 5, 11, 10 and 7, in the order below, and 7, 3, 8, 6 and 3 (counting the conversion of b to a types.Tensor, a copy
// on the heap, which is the caller's and is not counted now) before it stopped taking the result's shape and the
// result itself to the heap for a dst it can write to: with a dst that is an eager Tensor a call allocates nothing.
func TestMatMulTransposedAllocations(t *testing.T) {
	a2, b2 := operands(1, nil, 16, 8, 12, false, true)
	a3, b3 := operands(2, []int{3}, 16, 8, 12, true, false)
	for _, c := range []struct {
		name string
		a    Tensor
		b    types.Tensor
		dst  types.Tensor
		ta   bool
		tb   bool
		want float64
	}{
		{"2D, no dst", a2, b2, nil, false, true, matMulAllocs2D},
		{"2D, eager dst", a2, b2, garbage(16, 12), false, true, matMulAllocs2DDst},
		{"2D, dst that is not an eager Tensor", a2, b2, wrapped{garbage(16, 12)}, false, true, matMulAllocs2DWrapped},
		{"batched, no dst", a3, b3, nil, true, false, matMulAllocsBatched},
		{"batched, eager dst", a3, b3, garbage(3, 16, 12), true, false, matMulAllocsBatchedDst},
	} {
		got := testing.AllocsPerRun(50, func() { c.a.MatMulTransposed(c.dst, c.b, c.ta, c.tb) })
		t.Logf("%s: %v allocations", c.name, got)
		if got != c.want {
			t.Errorf("%s: %v allocations, want %v", c.name, got, c.want)
		}
	}
}

// Allocations of one call.
const (
	matMulAllocs2D         = 5
	matMulAllocs2DDst      = 0
	matMulAllocs2DWrapped  = 6
	matMulAllocsBatched    = 5
	matMulAllocsBatchedDst = 0
)
