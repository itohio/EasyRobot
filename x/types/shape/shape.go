package shape

import (
	"fmt"
)

// MAX_DIMS is the maximum tensor rank (number of dimensions) that code using fixed-size stack arrays
// for shapes and strides supports.
const MAX_DIMS = 16

// Shape represents tensor dimensions.
type Shape []int

// NewShape returns dims as a Shape. It does not copy: the Shape and dims share one backing array, so a write through
// either is seen by the other. It allocates nothing, which matters because tensor code calls it per operation. Pass
// a copy (or the Clone of a Shape) when the slice will be changed later.
func NewShape(dims ...int) Shape {
	return dims
}

// Rank returns the number of dimensions.
func (s Shape) Rank() int {
	return len(s)
}

// Size returns total number of elements represented by the shape.
// Scalars (len=0) report size 1.
// Uses optimized helper function for non-empty shapes.
func (s Shape) Size() int {
	if len(s) == 0 {
		return 1
	}
	return SizeFromShape(s)
}

// Equal checks if two shapes are equal.
func (s Shape) Equal(other Shape) bool {
	if s.Rank() != other.Rank() {
		return false
	}
	for i := range s {
		if s[i] != other[i] {
			return false
		}
	}
	return true
}

// Strides computes row-major strides for the shape.
// It writes into dst when dst is long enough and allocates the result when dst is nil or short.
func (s Shape) Strides(dst []int) []int {
	return ComputeStrides(dst, s)
}

// IsContiguous reports whether the given strides describe a dense row-major layout.
// It allocates nothing.
func (s Shape) IsContiguous(strides []int) bool {
	return IsContiguous(strides, s)
}

// ValidateAxes ensures axes are in range and unique. It reads axes and neither reorders nor allocates; the first
// fault in the order of axes is reported (a duplicate at its second occurrence).
func (s Shape) ValidateAxes(axes []int) error {
	if len(s) == 0 {
		return fmt.Errorf("tensor: empty shape")
	}
	if len(axes) == 0 {
		return nil
	}
	max := len(s)
	for i, axis := range axes {
		if axis < 0 || axis >= max {
			return fmt.Errorf("tensor: axis %d out of range for rank %d", axis, max)
		}
		for _, earlier := range axes[:i] {
			if earlier == axis {
				return fmt.Errorf("tensor: duplicate axis %d", axis)
			}
		}
	}
	return nil
}

// ToSlice returns the shape as a []int, nil for an empty shape. It does not copy: the result shares the backing array
// of s, so a write through either is seen by the other. It allocates nothing, which matters because tensor code
// calls it per operation. Use append([]int(nil), s...) for an independent slice.
func (s Shape) ToSlice() []int {
	if len(s) == 0 {
		return nil
	}

	return []int(s)
}

// Clone returns a copy of s that shares nothing with it: nil for a nil shape, otherwise a new slice of exactly
// len(s) elements (one allocation).
func (s Shape) Clone() Shape {
	if s == nil {
		return nil
	}
	out := make(Shape, len(s))
	copy(out, s)
	return out
}
