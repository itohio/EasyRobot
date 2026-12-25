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

	in1d, in1dMat := makeBenchTensor(shape.NewShape(2, 3, 16)), makeBenchTensor(shape.NewShape(3, 16))
	kernel1d, bias1d := boxed(4, 3, 3), boxed(4)
	conv1dDst, conv1dMatDst := boxed(2, 4, 16), boxed(4, 16)
	upIn := makeBenchTensor(shape.NewShape(2, 3, 4, 4))
	upKernel, upDst := boxed(3, 4, 3, 3), boxed(2, 4, 7, 7)
	kernelGradOut, kernelGradDst := boxed(2, 4, 8, 8), boxed(4, 3, 3, 3)
	kernelGradOut1d, kernelGrad1dDst := boxed(2, 4, 16), boxed(4, 3, 3)
	cols, colsDst := makeBenchTensor(shape.NewShape(32, 12)), boxed(32, 12)
	imageDst := boxed(2, 3, 8, 8)
	var indices types.Tensor = New(types.INT32, shape.NewShape(2, 3, 4, 4))
	poolGrad := boxed(2, 3, 4, 4)
	globalDst := boxed(2, 3)

	for _, c := range []struct {
		name   string
		pooled bool // takes a scratch buffer from buffer.Pool: not counted under -race, which makes sync.Pool drop Puts
		run    func()
	}{
		{"MatMul 2D", false, func() { a2.MatMul(d2, b2) }},
		{"MatMul batched", false, func() { a3.MatMul(d3, b3) }},
		{"MatMul [B,M,K] x [K,N]", false, func() { a3.MatMul(d3, bShared) }},
		{"MatMul [M,K] x [B,K,N]", false, func() { aShared.MatMul(d3, bBatch) }},
		{"MatMulTransposed NN", false, func() { a2.MatMulTransposed(d2, b2, false, false) }},
		{"MatMulTransposed NT", false, func() { a2.MatMulTransposed(d2, bT, false, true) }},
		{"MatMulTransposed TN", false, func() { aT.MatMulTransposed(d2, b2, true, false) }},
		{"Softmax 1D", false, func() { vec.Softmax(0, vecDst) }},
		{"Softmax 2D dim 0", false, func() { mat.Softmax(0, matDst) }},
		{"Softmax 2D dim 1", false, func() { mat.Softmax(1, matDst) }},
		{"L2Normalize 1D", false, func() { vec.L2Normalize(vecDst, 0) }},
		{"L2Normalize 2D dim 0", false, func() { mat.L2Normalize(matDst, 0) }},
		{"L2Normalize 2D dim 1", false, func() { mat.L2Normalize(matDst, 1) }},
		// The slices are literals: a call whose arguments the caller builds must not make them escape either.
		{"Conv2D with bias", false, func() { in.Conv2D(convDst, kernel, bias, []int{1, 1}, []int{1, 1}) }},
		{"Conv2D without bias", false, func() { in.Conv2D(convDst, kernel, nil, []int{1, 1}, []int{1, 1}) }},
		{"MaxPool2D", false, func() { in.MaxPool2D(poolDst, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"MaxPool2D padded", false, func() { in.MaxPool2D(padPoolDst, []int{3, 3}, []int{2, 2}, []int{1, 1}) }},
		{"AvgPool2D", false, func() { in.AvgPool2D(poolDst, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"Conv1D, 3D input", false, func() { in1d.Conv1D(conv1dDst, kernel1d, bias1d, 1, 1) }},
		{"Conv1D, 2D input", false, func() { in1dMat.Conv1D(conv1dMatDst, kernel1d, nil, 1, 1) }},
		{"Conv2DTransposed", false, func() { upIn.Conv2DTransposed(upDst, upKernel, nil, []int{2, 2}, []int{1, 1}) }},
		{"Conv2DKernelGrad", false, func() { in.Conv2DKernelGrad(kernelGradDst, kernelGradOut, kernelGradDst, []int{1, 1}, []int{1, 1}) }},
		{"Conv1DKernelGrad", true, func() { in1d.Conv1DKernelGrad(kernelGrad1dDst, kernelGradOut1d, kernelGrad1dDst, 1, 1) }},
		{"Im2Col", false, func() { in.Im2Col(colsDst, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"Col2Im", false, func() { cols.Col2Im(imageDst, []int{2, 3, 8, 8}, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"MaxPool2DWithIndices", false, func() { in.MaxPool2DWithIndices(poolDst, indices, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"MaxPool2DBackward", false, func() { in.MaxPool2DBackward(imageDst, poolGrad, indices, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"AvgPool2DBackward", false, func() { in.AvgPool2DBackward(imageDst, poolGrad, []int{2, 2}, []int{2, 2}, []int{0, 0}) }},
		{"GlobalAvgPool2D", false, func() { in.GlobalAvgPool2D(globalDst) }},
		{"AdaptiveAvgPool2D", false, func() { in.AdaptiveAvgPool2D(poolDst, []int{4, 4}) }},
	} {
		if c.pooled && raceOn {
			continue
		}
		c.run() // the first call may fill a pool or a cache
		if got := testing.AllocsPerRun(50, c.run); got != 0 {
			t.Errorf("%s: %v allocations per call with a destination, want 0", c.name, got)
		}
	}
}
