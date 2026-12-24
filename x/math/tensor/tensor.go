package tensor

import (
	"github.com/itohio/EasyRobot/x/math/tensor/eager"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// Tensor is an alias of types.Tensor.
type Tensor = types.Tensor

// DataType is an alias of types.DataType.
type DataType = types.DataType

const (
	// DT_UNKNOWN is the zero DataType, meaning no known element type.
	DT_UNKNOWN DataType = types.DT_UNKNOWN
	// DTINT48 is types.INT48: 4-bit integers stored unpacked in 8-bit elements.
	DTINT48 DataType = types.INT48
	// DTINT8 is types.INT8: 8-bit signed integers.
	DTINT8 DataType = types.INT8
	// DTINT16 is types.INT16: 16-bit signed integers.
	DTINT16 DataType = types.INT16
	// DTFP16 is types.FP16: 16-bit floating point. It has no Go slice type, so New panics for it.
	DTFP16 DataType = types.FP16
	// DTFP32 is types.FP32: 32-bit floating point.
	DTFP32 DataType = types.FP32
	// DTFP64 is types.FP64: 64-bit floating point.
	DTFP64 DataType = types.FP64
)

// NewShape returns dimensions as a shape without copying; see shape.NewShape.
func NewShape(dimensions ...int) shape.Shape {
	return shape.NewShape(dimensions...)
}

// New returns a contiguous tensor of dtype and shape. Its elements are not guaranteed to be zero (the backing slice
// comes from a buffer pool, except for FP64). It panics if dtype has no backing slice type.
func New(dtype types.DataType, shape shape.Shape) eager.Tensor {
	return eager.New(dtype, shape)
}

// NewAs creates a new tensor with the same data type and shape as the given tensor.
func NewAs(t types.Tensor) types.Tensor {
	return eager.NewAs(t)
}

// Empty creates an empty tensor of given data type.
func Empty(dt types.DataType) eager.Tensor {
	return eager.Empty(dt)
}

// EmptyLike creates an empty tensor with the same data type as the given tensor.
func EmptyLike(t types.Tensor) eager.Tensor {
	return eager.EmptyLike(t)
}

// FromArray wraps data[:shape.Size()] as a tensor without copying, so the tensor aliases data. It panics if data is
// shorter than the shape size.
func FromArray[T types.DataElementType](shape shape.Shape, data []T) eager.Tensor {
	return eager.FromArray(shape, data)
}

// FromFloat32 constructs an FP32 tensor from an existing backing slice.
// The slice is used directly (no copy); it must hold at least shape.Size() elements or FromFloat32 panics
// (a nil slice only fits a shape of size 0).
func FromFloat32(shape shape.Shape, data []float32) eager.Tensor {
	return eager.FromFloat32(shape, data)
}

// ZerosLike creates a new tensor with the same shape as t, filled with zeros.
func ZerosLike(t types.Tensor) types.Tensor {
	return eager.ZerosLike(t)
}

// OnesLike creates a new tensor with the same shape as t, filled with ones.
func OnesLike(t types.Tensor) types.Tensor {
	return eager.OnesLike(t)
}

// FullLike creates a new tensor with the same shape as t, filled with the given value.
func FullLike(t types.Tensor, value float32) types.Tensor {
	return eager.FullLike(t, value)
}

// IsNil checks whether the tensor is nil or empty.
// Returns true if t is nil, or if t.Shape() is nil, or if t.Empty() is true.
func IsNil(t types.Tensor) bool {
	return eager.IsNil(t)
}

// RNG interface for random number generation used in initialization.
// This extends types.RNG with NormFloat64() for normal distribution initialization.
type RNG = types.RNG

// XavierUniform creates a new tensor with the given data type and shape,
// and initializes it with Xavier/Glorot uniform initialization.
// For weights, limit = sqrt(6 / (fanIn + fanOut))
// Returns a new initialized tensor.
func XavierUniform(dtype DataType, shape shape.Shape, fanIn, fanOut int, rng RNG) Tensor {
	return eager.XavierUniform(dtype, shape, fanIn, fanOut, rng)
}

// XavierNormal creates a new tensor with the given data type and shape,
// and initializes it with Xavier/Glorot normal initialization.
// For weights, stddev = sqrt(2 / (fanIn + fanOut))
// Returns a new initialized tensor.
func XavierNormal(dtype DataType, shape shape.Shape, fanIn, fanOut int, rng RNG) Tensor {
	return eager.XavierNormal(dtype, shape, fanIn, fanOut, rng)
}

// XavierUniformLike creates a new tensor with the same data type and shape as the reference tensor,
// and initializes it with Xavier/Glorot uniform initialization.
// For weights, limit = sqrt(6 / (fanIn + fanOut))
// Returns a new initialized tensor.
func XavierUniformLike(ref Tensor, fanIn, fanOut int, rng RNG) Tensor {
	return eager.XavierUniformLike(ref, fanIn, fanOut, rng)
}

// XavierNormalLike creates a new tensor with the same data type and shape as the reference tensor,
// and initializes it with Xavier/Glorot normal initialization.
// For weights, stddev = sqrt(2 / (fanIn + fanOut))
// Returns a new initialized tensor.
func XavierNormalLike(ref Tensor, fanIn, fanOut int, rng RNG) Tensor {
	return eager.XavierNormalLike(ref, fanIn, fanOut, rng)
}

// Package-level convenience wrappers for destination-based operations.
// These functions create new tensors and call the destination-based interface methods.
// For zero-allocation patterns, use the interface methods directly with a pre-allocated destination.

// Add performs element-wise addition: result = t + other (matches tf.add).
// Creates a new tensor and returns it.
func Add(t, other Tensor) Tensor {
	dst := NewAs(t)
	t.Add(dst, other)
	return dst
}

// Subtract performs element-wise subtraction: result = t - other (matches tf.subtract).
// Creates a new tensor and returns it.
func Subtract(t, other Tensor) Tensor {
	dst := NewAs(t)
	t.Subtract(dst, other)
	return dst
}

// Multiply performs element-wise multiplication: result = t * other (matches tf.multiply).
// Creates a new tensor and returns it.
func Multiply(t, other Tensor) Tensor {
	dst := NewAs(t)
	t.Multiply(dst, other)
	return dst
}

// Divide performs element-wise division: result = t / other (matches tf.divide).
// Creates a new tensor and returns it.
func Divide(t, other Tensor) Tensor {
	dst := NewAs(t)
	t.Divide(dst, other)
	return dst
}

// ScalarMul multiplies the tensor by a scalar: result = scalar * t (matches tf.scalar_mul).
// Creates a new tensor and returns it.
func ScalarMul(t Tensor, scalar float64) Tensor {
	dst := NewAs(t)
	t.ScalarMul(dst, scalar)
	return dst
}

// AddScalar adds a scalar value to all elements: result[i] = t[i] + scalar.
// Creates a new tensor and returns it.
func AddScalar(t Tensor, scalar float64) Tensor {
	dst := NewAs(t)
	t.AddScalar(dst, scalar)
	return dst
}

// SubScalar subtracts a scalar value from all elements: result[i] = t[i] - scalar.
// Creates a new tensor and returns it.
func SubScalar(t Tensor, scalar float64) Tensor {
	dst := NewAs(t)
	t.SubScalar(dst, scalar)
	return dst
}

// MulScalar multiplies all elements by a scalar: result[i] = t[i] * scalar.
// Creates a new tensor and returns it.
func MulScalar(t Tensor, scalar float64) Tensor {
	dst := NewAs(t)
	t.MulScalar(dst, scalar)
	return dst
}

// DivScalar divides all elements by a scalar: result[i] = t[i] / scalar.
// Creates a new tensor and returns it.
func DivScalar(t Tensor, scalar float64) Tensor {
	dst := NewAs(t)
	t.DivScalar(dst, scalar)
	return dst
}
