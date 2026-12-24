package dsp

import (
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// lutCache is the twiddle-factor LUT an FFT keeps between calls: one tensor, grown when a transform needs more room, and
// the transform size it was last filled for.
type lutCache struct {
	t       types.Tensor
	size    int // transform size t was filled for; 0 when it holds nothing valid
	factors int // twiddle factors the fill produced for size
}

// release returns the tensor to its pool and empties the cache.
func (c *lutCache) release() {
	if tensor.IsNil(c.t) {
		return
	}
	c.t.Release()
	c.t = nil
	c.size = 0
	c.factors = 0
}

// lutFor returns the LUT of a transform of the given size, and its number of twiddle factors (0: no LUT for this size).
// It grows c to length(size) elements of type dt when it is smaller, and runs fill into it when c was last filled for
// another size. length and fill are the data type's primitives (fp32.ComputeFFTLUT and fp32.FillFFTLUT, or the c64 pair).
func lutFor[T float32 | complex64](c *lutCache, dt types.DataType, size int, length func(int) int, fill func([]T, int) int) ([]T, int) {
	required := length(size)
	if tensor.IsNil(c.t) || c.t.Size() < required {
		c.release()
		c.t = tensor.New(dt, shape.NewShape(required))
	}
	data := types.GetTensorData[[]T](c.t)
	if c.size != size {
		c.factors = fill(data[:required], size)
		c.size = size
	}
	if c.factors == 0 {
		return nil, 0
	}
	return data[:required], c.factors
}
