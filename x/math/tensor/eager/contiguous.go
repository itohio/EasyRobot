package eager

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// The convolutions, pooling and normalisations walk the buffers of their operands and destinations linearly. A strided
// operand or destination (a column range of a larger tensor, a transposed view) is therefore handed to them as a
// contiguous stand-in: the operands are copied, a destination is a scratch tensor that is copied back. Nothing of this
// runs for contiguous tensors: the methods test them first with allContiguous.

// contiguousOrNil reports whether x can be walked linearly: it is absent (nil or empty) or contiguous.
func contiguousOrNil(x types.Tensor) bool {
	return x == nil || x.Empty() || x.IsContiguous()
}

// allContiguous reports whether every x is absent or contiguous.
func allContiguous(xs ...types.Tensor) bool {
	for _, x := range xs {
		if !contiguousOrNil(x) {
			return false
		}
	}
	return true
}

// contiguousCopy returns x itself when it is absent or contiguous, else a contiguous copy of its elements.
func contiguousCopy(x types.Tensor) types.Tensor {
	if contiguousOrNil(x) {
		return x
	}
	c := New(x.DataType(), x.Shape())
	c.Copy(x)
	return c
}

// contiguous returns the receiver itself when it is contiguous, else a contiguous copy of its elements.
func (t Tensor) contiguous() Tensor {
	if t.IsContiguous() {
		return t
	}
	c := New(t.DataType(), t.Shape())
	c.Copy(t)
	return c
}

// scratchFor returns the tensor an operation writes to in place of dst: dst itself when it is absent or contiguous,
// else (strided is true) a contiguous scratch tensor holding dst's elements, to be copied back by finishScratch.
func scratchFor(dst types.Tensor) (target types.Tensor, strided bool) {
	if contiguousOrNil(dst) {
		return dst, false
	}
	c := New(dst.DataType(), dst.Shape())
	c.Copy(dst)
	return c, true
}

// finishScratch returns what an operation that wrote to a scratchFor target returns: the result itself, or, when dst
// is strided, dst after the result is copied into it.
func finishScratch(dst, result types.Tensor, strided bool) types.Tensor {
	if strided {
		return dst.Copy(result)
	}
	return result
}
