package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// TestMatMulTransposedAllocations pins the allocations of one call. Before MatMulTransposed was split they were
// 9, 5, 11, 10 and 7, in the order below; the data of t and of the result is now taken without converting each
// Tensor to a types.Tensor (a copy on the heap), and the batched path no longer takes it twice.
func TestMatMulTransposedAllocations(t *testing.T) {
	a2, b2 := operands(1, nil, 16, 8, 12, false, true)
	a3, b3 := operands(2, []int{3}, 16, 8, 12, true, false)
	for _, c := range []struct {
		name string
		a    Tensor
		b    Tensor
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
	matMulAllocs2D         = 7
	matMulAllocs2DDst      = 3
	matMulAllocs2DWrapped  = 8
	matMulAllocsBatched    = 6
	matMulAllocsBatchedDst = 3
)
