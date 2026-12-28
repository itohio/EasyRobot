package types

// ElementWise defines element-wise operations on tensors.
// This interface contains operations that apply functions element-by-element.
//
// Two families, which differ in what a nil dst means (the eager backend is the reference; its table is in the tensor SPEC.md):
//
//   - The 19 arithmetic, scalar and unary methods (Add, Subtract, Multiply, Divide, ScalarMul, AddScalar, SubScalar, MulScalar,
//     DivScalar, Square, Sqrt, Exp, Log, Pow, Abs, Sign, Cos, Sin, Negative) work in place when dst is nil: the receiver holds the
//     result and is returned. With a dst they leave the receiver unchanged and return dst.
//   - The 12 comparisons and Where never modify the receiver: with a nil dst they return a new tensor, with a dst they return dst.
//
// A method that takes a nil or empty tensor as an operand returns without writing anything, as each method says.
type ElementWise interface {
	// Binary operations (destination-based)

	// Add performs element-wise addition: dst = t + other (matches tf.add).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) or a nil other is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if the shapes of t, other and dst differ.
	// dst may be t but must not be other: on contiguous tensors t is copied into dst before other is added to it.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Add(dst Tensor, other Tensor) Tensor

	// Subtract performs element-wise subtraction: dst = t - other (matches tf.subtract).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) or a nil other is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if the shapes of t, other and dst differ.
	// dst may be t but must not be other: on contiguous tensors t is copied into dst before other is subtracted from it.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Subtract(dst Tensor, other Tensor) Tensor

	// Multiply performs element-wise multiplication: dst = t * other (matches tf.multiply).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) or a nil other is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if the shapes of t, other and dst differ.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Multiply(dst Tensor, other Tensor) Tensor

	// Divide performs element-wise division: dst = t / other (matches tf.divide).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) or a nil other is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if the shapes of t, other and dst differ.
	// Division by zero does not panic and writes no Inf: where other[i] is 0 the element is skipped and dst[i] keeps its previous
	// value (t[i] when in place, whatever dst held with a dst).
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Divide(dst Tensor, other Tensor) Tensor

	// ScalarMul multiplies the tensor by a scalar: dst = scalar * t (matches tf.scalar_mul).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	ScalarMul(dst Tensor, scalar float64) Tensor

	// Scalar operations (destination-based)

	// AddScalar adds a scalar value to all elements: dst[i] = t[i] + scalar.
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	AddScalar(dst Tensor, scalar float64) Tensor

	// SubScalar subtracts a scalar value from all elements: dst[i] = t[i] - scalar.
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	SubScalar(dst Tensor, scalar float64) Tensor

	// MulScalar multiplies all elements by a scalar: dst[i] = t[i] * scalar.
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// It is ScalarMul under another name.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	MulScalar(dst Tensor, scalar float64) Tensor

	// DivScalar divides all elements by a scalar: dst[i] = t[i] / scalar.
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// A zero scalar does not panic and writes nothing: every element of dst keeps its previous value (t's when in place).
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	DivScalar(dst Tensor, scalar float64) Tensor

	// Unary operations (destination-based)

	// Square computes element-wise square: dst[i] = t[i]^2 (matches tf.square).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Square(dst Tensor) Tensor

	// Sqrt computes element-wise square root: dst[i] = sqrt(t[i]) (matches tf.sqrt).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// A negative element does not panic: its square root is 0.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Sqrt(dst Tensor) Tensor

	// Exp computes element-wise exponential: dst[i] = exp(t[i]) (matches tf.exp).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// The result saturates: +Inf above 88 and 0 below -88.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Exp(dst Tensor) Tensor

	// Log computes element-wise natural logarithm: dst[i] = log(t[i]) (matches tf.log).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// A zero or negative element does not panic: its logarithm is -Inf.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Log(dst Tensor) Tensor

	// Pow computes element-wise power: dst[i] = t[i]^power (matches tf.pow).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// A negative base with a non-integer power gives NaN; 0 to a negative power gives +Inf. Neither panics.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Pow(dst Tensor, power float64) Tensor

	// Abs computes element-wise absolute value: dst[i] = |t[i]| (matches tf.abs).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Abs(dst Tensor) Tensor

	// Sign computes element-wise sign: dst[i] = sign(t[i]) (-1, 0, or 1) (matches tf.sign).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	Sign(dst Tensor) Tensor

	// Cos computes element-wise cosine: dst[i] = cos(t[i]) (matches tf.cos).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Cos(dst Tensor) Tensor

	// Sin computes element-wise sine: dst[i] = sin(t[i]) (matches tf.sin).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32 tensors only; any other data type panics ("unsupported data type").
	Sin(dst Tensor) Tensor

	// Negative computes element-wise negation: dst[i] = -t[i] (matches tf.negative).
	// With a nil dst the operation is in place: t holds the result and the method returns t.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst; dst may be t.
	// An empty t (no shape) is not an error: the method returns t unchanged and writes nothing, not even to dst.
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	Negative(dst Tensor) Tensor

	// Comparison Operations

	// Equal returns a tensor with 1 where t == other, 0 otherwise.
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape) or other is nil or has no shape.
	// Panics if the shapes of t and other (or of dst) differ.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	Equal(dst Tensor, other Tensor) Tensor

	// Greater returns a tensor with 1 where t > other, 0 otherwise (matches tf.greater).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape) or other is nil or has no shape.
	// Panics if the shapes of t and other (or of dst) differ.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	Greater(dst Tensor, other Tensor) Tensor

	// Less returns a tensor with 1 where t < other, 0 otherwise.
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape) or other is nil or has no shape.
	// Panics if the shapes of t and other (or of dst) differ.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	Less(dst Tensor, other Tensor) Tensor

	// NotEqual returns a tensor with 1 where t != other, 0 otherwise (matches tf.not_equal).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape) or other is nil or has no shape.
	// Panics if the shapes of t and other (or of dst) differ.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	NotEqual(dst Tensor, other Tensor) Tensor

	// GreaterEqual returns a tensor with 1 where t >= other, 0 otherwise (matches tf.greater_equal).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape) or other is nil or has no shape.
	// Panics if the shapes of t and other (or of dst) differ.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	GreaterEqual(dst Tensor, other Tensor) Tensor

	// LessEqual returns a tensor with 1 where t <= other, 0 otherwise (matches tf.less_equal).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape) or other is nil or has no shape.
	// Panics if the shapes of t and other (or of dst) differ.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	LessEqual(dst Tensor, other Tensor) Tensor

	// Comparison operations (tensor-scalar, destination-based)

	// EqualScalar returns a tensor with 1 where t == scalar, 0 otherwise (matches tf.equal with scalar).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape).
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	EqualScalar(dst Tensor, scalar float64) Tensor

	// NotEqualScalar returns a tensor with 1 where t != scalar, 0 otherwise (matches tf.not_equal with scalar).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape).
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	NotEqualScalar(dst Tensor, scalar float64) Tensor

	// GreaterScalar returns a tensor with 1 where t > scalar, 0 otherwise (matches tf.greater with scalar).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape).
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	GreaterScalar(dst Tensor, scalar float64) Tensor

	// LessScalar returns a tensor with 1 where t < scalar, 0 otherwise (matches tf.less with scalar).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape).
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	LessScalar(dst Tensor, scalar float64) Tensor

	// GreaterEqualScalar returns a tensor with 1 where t >= scalar, 0 otherwise (matches tf.greater_equal with scalar).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape).
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	GreaterEqualScalar(dst Tensor, scalar float64) Tensor

	// LessEqualScalar returns a tensor with 1 where t <= scalar, 0 otherwise (matches tf.less_equal with scalar).
	// Writes 1 where the condition holds and 0 where it does not, in t's data type (the result is not a boolean tensor).
	// With a nil dst it returns a new tensor of t's data type and shape and leaves t unchanged.
	// With a dst (the shape of t) it writes the result to dst, leaves t unchanged and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape).
	// Panics if dst has another shape than t.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	LessEqualScalar(dst Tensor, scalar float64) Tensor

	// Conditional Operations

	// Where performs element-wise selection: dst[i] = condition[i] ? a[i] : b[i] (matches tf.where). A condition element selects a when it is greater than 0, else b.
	// With a nil dst it returns a new tensor of t's data type and shape (t only gives the shape and data type; its elements are not read)
	// and leaves every argument unchanged. With a dst (the shape of t) it writes the result to dst and returns dst.
	// Returns a nil Tensor, writing nothing, when t is empty (no shape) or condition, a or b is nil or has no shape.
	// condition, a and b must have t's data type. Panics if the shapes of t, condition, a, b (or dst) differ.
	// eager: float32, float64, int, int8, int16, int32, int64 tensors; any other data type panics ("unsupported data type").
	Where(dst Tensor, condition, a, b Tensor) Tensor
}
