package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// TestMatMulTransposedAllocations pins the allocations of one call: the numbers measured before the method was
// split into steps, but for the batched calls, which allocate two fewer since the data of A and of the result
// are no longer taken from their tensors a second time.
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
	matMulAllocs2D         = 9
	matMulAllocs2DDst      = 5
	matMulAllocs2DWrapped  = 11
	matMulAllocsBatched    = 8
	matMulAllocsBatchedDst = 5
)
