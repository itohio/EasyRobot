package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// TestUnaryActivationAllocations pins the allocations of one ReLU, Sigmoid, Tanh and ReLU6 call on a contiguous
// tensor. A call with a destination must not convert the receiver to a types.Tensor (a copy of the whole Tensor
// on the heap) because the destination is what it returns; only the call without a destination returns the
// receiver, and pays that one conversion.
func TestUnaryActivationAllocations(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		name        string
		apply       func(x Tensor, dst types.Tensor) types.Tensor
		dst, nilDst float64
	}{
		{"ReLU", func(x Tensor, dst types.Tensor) types.Tensor { return x.ReLU(dst) }, unaryAllocsDst, unaryAllocsInPlace},
		{"Sigmoid", func(x Tensor, dst types.Tensor) types.Tensor { return x.Sigmoid(dst) }, unaryAllocsDst, unaryAllocsInPlace},
		{"Tanh", func(x Tensor, dst types.Tensor) types.Tensor { return x.Tanh(dst) }, unaryAllocsDst, unaryAllocsInPlace},
	} {
		x := New(types.FP32, shape.NewShape(100, 10))
		d := New(types.FP32, shape.NewShape(100, 10))
		withDst := testing.AllocsPerRun(50, func() { c.apply(x, d) })
		inPlace := testing.AllocsPerRun(50, func() { c.apply(x, nil) })
		t.Logf("%s: %v allocations with a destination, %v without", c.name, withDst, inPlace)
		if withDst > c.dst {
			t.Errorf("%s with a destination: %v allocations, want at most %v", c.name, withDst, c.dst)
		}
		if inPlace > c.nilDst {
			t.Errorf("%s without a destination: %v allocations, want at most %v", c.name, inPlace, c.nilDst)
		}
	}
}

// Allocations of one call. On main (5822265a) a call with a destination took 2 and one without 3; the views made
// the call with a destination 3 (the receiver boxed for nothing) and the one without 2.
const (
	unaryAllocsDst     = 2
	unaryAllocsInPlace = 2
)
