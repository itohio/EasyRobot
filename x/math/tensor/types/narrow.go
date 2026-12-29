package types

import "github.com/itohio/EasyRobot/x/types/shape"

// Describer is what a tensor is made of, without its elements: element type, shape, size and whether it is empty.
// A marshaller or a validator that only describes or checks a tensor takes this and accepts any Tensor.
type Describer interface {
	// DataType returns the tensor's data type.
	DataType() DataType
	// Shape returns the tensor's shape.
	Shape() shape.Shape
	// Size returns the total number of elements.
	Size() int
	// Empty reports whether the tensor has no elements.
	Empty() bool
}

var _ Describer = Tensor(nil)
