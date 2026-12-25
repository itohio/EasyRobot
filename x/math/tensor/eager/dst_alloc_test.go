package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// boxed returns a filled tensor of shape dims as a types.Tensor. A test passes its operands boxed already: converting a
// Tensor to a types.Tensor at the call copies it to the heap, which is the caller's allocation, not the operation's.
func boxed(dims ...int) types.Tensor { return makeBenchTensor(shape.NewShape(dims...)) }

// TestOperationsWithDestinationAllocateNothing pins, at 0, the allocations of one call of each operation that takes a
// destination, on contiguous operands: a caller that provides a dst does so to have none. The operations are
// not run through a benchmark: AllocsPerRun is exact and the test runs in milliseconds.
func TestOperationsWithDestinationAllocateNothing(t *testing.T) {
	defer deadline(t)()

	a2, b2, d2 := makeBenchTensor(shape.NewShape(16, 8)), boxed(8, 12), boxed(16, 12)
	a3, b3, d3 := makeBenchTensor(shape.NewShape(3, 16, 8)), boxed(3, 8, 12), boxed(3, 16, 12)
	bShared := boxed(8, 12) // [K, N] for [B, M, K] x [K, N]
	aShared := makeBenchTensor(shape.NewShape(16, 8))
	bBatch := boxed(3, 8, 12) // [B, K, N] for [M, K] x [B, K, N]
	bT := boxed(12, 8)
	aT := makeBenchTensor(shape.NewShape(8, 16))

	vec, vecDst := makeBenchTensor(shape.NewShape(100)), boxed(100)
	mat, matDst := makeBenchTensor(shape.NewShape(10, 5)), boxed(10, 5)

	in := makeBenchTensor(shape.NewShape(2, 3, 8, 8))
	kernel, bias := boxed(4, 3, 3, 3), boxed(4)
	convDst, poolDst, padPoolDst := boxed(2, 4, 8, 8), boxed(2, 3, 4, 4), boxed(2, 3, 4, 4)

	for _, c := range []struct {
		name string
		run  func()
	}{
		{"MatMul 2D", func() { a2.MatMul(d2, b2) }},
		{"MatMul batched", func() { a3.MatMul(d3, b3) }},
		{"MatMul [B,M,K] x [K,N]", func() { a3.MatMul(d3, bShared) }},
		{"MatMul [M,K] x [B,K,N]", func() { aShared.MatMul(d3, bBatch) }},
		{"MatMulTransposed NN", func() { a2.MatMulTransposed(d2, b2, false, false) }},
		{"MatMulTransposed NT", func() { a2.MatMulTransposed(d2, bT, false, true) }},
		{"MatMulTransposed TN", func() { aT.MatMulTransposed(d2, b2, true, false) }},
		{"Softmax 1D", func() { vec.Softmax(0, vecDst) }},
		{"Softmax 2D dim 0", func() { mat.Softmax(0, matDst) }},
		{"Softmax 2D dim 1", func() { mat.Softmax(1, matDst) }},
		{"L2Normalize 1D", func() { vec.L2Normalize(vecDst, 0) }},
		{"L2Normalize 2D dim 0", func() { mat.L2Normalize(matDst, 0) }},
		{"L2Normalize 2D dim 1", func() { mat.L2Normalize(matDst, 1) }},
		// The slices are literals: a call whose arguments the caller builds must not make them escape either.
		{"Conv2D with bias", func() { in.Conv2D(convDst, kernel, bias, []int{1, 1}, []int{1, 1}) }},
		{"Conv2D without bias", func() { in.Conv2D(convDst, kernel, nil, []int{1, 1}, []int{1, 1}) }},
		{"MaxPool2D", func() { in.MaxPool2D(poolDst, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"MaxPool2D padded", func() { in.MaxPool2D(padPoolDst, []int{3, 3}, []int{2, 2}, []int{1, 1}) }},
		{"AvgPool2D", func() { in.AvgPool2D(poolDst, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
	} {
		c.run() // the first call may fill a pool or a cache
		if got := testing.AllocsPerRun(50, c.run); got != 0 {
			t.Errorf("%s: %v allocations per call with a destination, want 0", c.name, got)
		}
	}
}
