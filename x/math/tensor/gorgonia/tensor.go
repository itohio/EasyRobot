package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/eager"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
	"gorgonia.org/tensor"
)

// Tensor is a lightweight wrapper around gorgonia's tensor.Dense
// that implements the types.Tensor interface using value receivers.
type Tensor struct {
	dense tensor.Dense
}

// New creates a new tensor with the specified data type and shape.
// All elements are initialized to zero.
//
// Example:
//
//	t := gorgonia.New(types.FP32, 2, 3, 4) // Creates a [2, 3, 4] FP32 tensor
func New(dtype types.DataType, shape ...int) Tensor {
	var dt tensor.Dtype
	switch dtype {
	case types.FP32:
		dt = tensor.Float32
	case types.FP64:
		dt = tensor.Float64
	case types.INT:
		dt = tensor.Int
	case types.INT32:
		dt = tensor.Int32
	case types.INT64:
		dt = tensor.Int64
	case types.INT16:
		dt = tensor.Int16
	case types.INT8:
		dt = tensor.Int8
	default:
		dt = tensor.Float32
	}

	return Tensor{
		dense: *tensor.New(
			tensor.WithShape(shape...),
			tensor.Of(dt),
		),
	}
}

// NewFromDense creates a tensor wrapper from an existing gorgonia Dense tensor.
// The tensor is used by value (embedded copy).
func NewFromDense(d tensor.Dense) Tensor {
	return Tensor{dense: d}
}

// ToEagerTensor converts this gorgonia tensor to an eager_tensor.
// This creates a copy of the data.
func (t Tensor) ToEagerTensor() types.Tensor {
	dt := t.DataType()
	s := t.Shape()
	data := t.Data()

	// Create eager tensor with appropriate type using FromArray
	switch dt {
	case types.FP32:
		srcData := data.([]float32)
		dstData := make([]float32, len(srcData))
		copy(dstData, srcData)
		return eager.FromArray(s, dstData)
	case types.FP64:
		srcData := data.([]float64)
		dstData := make([]float64, len(srcData))
		copy(dstData, srcData)
		return eager.FromArray(s, dstData)
	case types.INT:
		srcData := data.([]int)
		dstData := make([]int, len(srcData))
		copy(dstData, srcData)
		return eager.FromArray(s, dstData)
	case types.INT32:
		srcData := data.([]int32)
		dstData := make([]int32, len(srcData))
		copy(dstData, srcData)
		return eager.FromArray(s, dstData)
	case types.INT64:
		srcData := data.([]int64)
		dstData := make([]int64, len(srcData))
		copy(dstData, srcData)
		return eager.FromArray(s, dstData)
	case types.INT16:
		srcData := data.([]int16)
		dstData := make([]int16, len(srcData))
		copy(dstData, srcData)
		return eager.FromArray(s, dstData)
	case types.INT8:
		srcData := data.([]int8)
		dstData := make([]int8, len(srcData))
		copy(dstData, srcData)
		return eager.FromArray(s, dstData)
	default:
		panic("gorgonia.ToEagerTensor: unsupported data type")
	}
}

// FromEagerTensor creates a gorgonia tensor from an eager tensor.
// This creates a copy of the data.
func FromEagerTensor(t types.Tensor) Tensor {
	dt := t.DataType()
	s := t.Shape()
	data := t.Data()

	var gdt tensor.Dtype
	switch dt {
	case types.FP32:
		gdt = tensor.Float32
	case types.FP64:
		gdt = tensor.Float64
	case types.INT:
		gdt = tensor.Int
	case types.INT32:
		gdt = tensor.Int32
	case types.INT64:
		gdt = tensor.Int64
	case types.INT16:
		gdt = tensor.Int16
	case types.INT8:
		gdt = tensor.Int8
	default:
		gdt = tensor.Float32
	}

	// Create new gorgonia tensor
	result := tensor.New(
		tensor.WithShape(s...),
		tensor.Of(gdt),
		tensor.WithBacking(data),
	)

	return Tensor{dense: *result}
}

// convertToEager is a helper to convert any tensor to eager format.
// If already eager, returns as-is. If gorgonia, converts via ToEagerTensor.
func convertToEager(t types.Tensor) types.Tensor {
	if t == nil {
		return nil
	}

	// If it's already a gorgonia tensor, convert it
	if gTensor, ok := t.(Tensor); ok {
		return gTensor.ToEagerTensor()
	}

	// Otherwise assume it's already eager or compatible
	return t
}

// Dense returns a copy of the underlying gorgonia Dense tensor.
func (t Tensor) Dense() tensor.Dense {
	return t.dense
}

// Verify that Tensor implements the types.Tensor interface at compile time.
var _ types.Tensor = Tensor{}

//
// Core Interface Implementation
//

// ID returns a unique identifier for the tensor (memory address of underlying data).
func (t Tensor) ID() uintptr {
	if t.dense.IsManuallyManaged() {
		return uintptr(t.dense.Uintptr())
	}
	return 0
}

// DataType returns the tensor's data type.
func (t Tensor) DataType() types.DataType {
	switch t.dense.Dtype() {
	case tensor.Float32:
		return types.FP32
	case tensor.Float64:
		return types.FP64
	case tensor.Int:
		return types.INT
	case tensor.Int32:
		return types.INT32
	case tensor.Int64:
		return types.INT64
	case tensor.Int16:
		return types.INT16
	case tensor.Int8:
		return types.INT8
	default:
		return types.DT_UNKNOWN
	}
}

// Data returns the underlying data storage.
func (t Tensor) Data() any {
	return t.dense.Data()
}

// Shape returns a copy of the tensor's shape.
func (t Tensor) Shape() shape.Shape {
	gShape := t.dense.Shape()
	if gShape == nil {
		return nil
	}
	shape := make(shape.Shape, len(gShape))
	copy(shape, gShape)
	return shape
}

// Rank returns the number of dimensions.
func (t Tensor) Rank() int {
	return t.dense.Dims()
}

// Size returns the total number of elements.
func (t Tensor) Size() int {
	return t.dense.Size()
}

// Empty returns true if the tensor is empty.
func (t Tensor) Empty() bool {
	return t.dense.Size() == 0
}

// Strides returns the tensor's strides.
func (t Tensor) Strides(dst []int) []int {
	gStrides := t.dense.Strides()
	if dst == nil || cap(dst) < len(gStrides) {
		dst = make([]int, len(gStrides))
	} else {
		dst = dst[:len(gStrides)]
	}
	copy(dst, gStrides)
	return dst
}

// IsContiguous reports whether the tensor is contiguous.
func (t Tensor) IsContiguous() bool {
	// gorgonia doesn't expose IsContiguous, assume true for now
	// TODO: Implement proper contiguous check
	return true
}

// Offset returns the base offset into the data slice.
func (t Tensor) Offset() int {
	return 0 // gorgonia manages this internally
}

// DataWithOffset returns the data slice adjusted by the tensor's offset.
func (t Tensor) DataWithOffset() any {
	return t.dense.Data()
}

// At returns the element at the given indices.
// When only one index is provided and tensor rank > 1, uses linear indexing.
func (t Tensor) At(indices ...int) float64 {
	// For scalars (rank 0), ignore indices and access directly
	if t.Rank() == 0 {
		val, err := t.dense.At()
		if err != nil {
			panic(err)
		}
		switch v := val.(type) {
		case float32:
			return float64(v)
		case float64:
			return v
		case int:
			return float64(v)
		case int32:
			return float64(v)
		case int64:
			return float64(v)
		case int16:
			return float64(v)
		case int8:
			return float64(v)
		default:
			panic("unsupported data type")
		}
	}

	// Handle linear indexing: single index for multi-dimensional tensor
	if len(indices) == 1 && t.Rank() > 1 {
		linearIdx := indices[0]

		// Convert linear index to multi-dimensional indices
		shape := t.dense.Shape()
		multiIdx := make([]int, len(shape))
		remaining := linearIdx
		for i := len(shape) - 1; i >= 0; i-- {
			multiIdx[i] = remaining % shape[i]
			remaining /= shape[i]
		}
		indices = multiIdx
	}

	val, err := t.dense.At(indices...)
	if err != nil {
		panic(err)
	}

	switch v := val.(type) {
	case float32:
		return float64(v)
	case float64:
		return v
	case int:
		return float64(v)
	case int32:
		return float64(v)
	case int64:
		return float64(v)
	case int16:
		return float64(v)
	case int8:
		return float64(v)
	default:
		panic("unsupported data type")
	}
}

// SetAt sets the element at the given indices.
// When only one index is provided and tensor rank > 1, uses linear indexing.
func (t Tensor) SetAt(value float64, indices ...int) {
	// Handle scalar tensors (rank 0) - no indices needed
	if t.Rank() == 0 {
		indices = nil
	} else if len(indices) == 1 && t.Rank() > 1 {
		// Handle linear indexing: single index for multi-dimensional tensor
		linearIdx := indices[0]

		// Convert linear index to multi-dimensional indices
		shape := t.dense.Shape()
		multiIdx := make([]int, len(shape))
		remaining := linearIdx
		for i := len(shape) - 1; i >= 0; i-- {
			multiIdx[i] = remaining % shape[i]
			remaining /= shape[i]
		}
		indices = multiIdx
	}

	// Convert value to appropriate type for the tensor
	var val any
	switch t.DataType() {
	case types.FP32:
		val = float32(value)
	case types.FP64:
		val = value
	case types.INT:
		val = int(value)
	case types.INT32:
		val = int32(value)
	case types.INT64:
		val = int64(value)
	case types.INT16:
		val = int16(value)
	case types.INT8:
		val = int8(value)
	default:
		val = value
	}

	err := t.dense.SetAt(val, indices...)
	if err != nil {
		panic(err)
	}
}

// Elements creates an iterator over tensor elements.
func (t Tensor) Elements(fixedAxisValuePairs ...int) func(func(types.Element) bool) {
	return func(yield func(types.Element) bool) {
		// For now, implement simple iteration over all elements
		// TODO: Handle fixedAxisValuePairs
		it := t.dense.Iterator()
		for _, err := it.Next(); err == nil; _, err = it.Next() {
			idx := it.Coord()
			elem := &element{t: t, indices: idx}
			if !yield(elem) {
				return
			}
		}
	}
}

// Release allows tensors backed by pooled storage to return their buffers.
func (t Tensor) Release() {
	// gorgonia manages memory internally, nothing to do here
}

//
// Manipulation Interface Implementation
//

//
// ElementWise Interface Implementation
//

//
// Math Interface Implementation
//

//
// Normalizations Interface Implementation
//

//
// Activations Interface Implementation
//

//
// Convolutions Interface Implementation
//

//
// Pooling Interface Implementation
//

//
// Dropout Interface Implementation
//
