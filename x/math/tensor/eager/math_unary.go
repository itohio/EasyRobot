// Element-wise unary functions: square, square root, exp, log, power, abs, sign, trigonometry and negation.

package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/iter"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
)

// Square computes element-wise square: dst[i] = t[i]^2 (matches tf.square).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Square(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Square: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemSquare(dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Square: unsupported data type: %T", tData))
	}
	return result
}

// Sqrt computes element-wise square root: dst[i] = sqrt(t[i]) (matches tf.sqrt).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Sqrt(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Sqrt: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemSqrt(dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Sqrt: unsupported data type: %T", tData))
	}
	return result
}

// Exp computes element-wise exponential: dst[i] = exp(t[i]) (matches tf.exp).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Exp(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Exp: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemExp(dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Exp: unsupported data type: %T", tData))
	}
	return result
}

// Log computes element-wise natural logarithm: dst[i] = log(t[i]) (matches tf.log).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Log(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Log: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemLog(dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Log: unsupported data type: %T", tData))
	}
	return result
}

// Pow computes element-wise power: dst[i] = t[i]^power (matches tf.pow).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Pow(dst types.Tensor, power float64) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Pow: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		power32 := float32(power)
		fp32.ElemPow(dstData, tData, power32, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Pow: unsupported data type: %T", tData))
	}
	return result
}

// Abs computes element-wise absolute value: dst[i] = |t[i]| (matches tf.abs).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Abs(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Abs: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemAbs(dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Abs: unsupported data type: %T", tData))
	}
	return result
}

// Sign computes element-wise sign: dst[i] = sign(t[i]) (-1, 0, or 1) (matches tf.sign).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Sign(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Sign: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		iter.ElemSignStrided[float32](dstData, tData, shape, dstStrides, tStrides)
	case []float64:
		dstData := types.GetTensorData[[]float64](result)
		iter.ElemSignStrided[float64](dstData, tData, shape, dstStrides, tStrides)
	case []int32:
		dstData := types.GetTensorData[[]int32](result)
		iter.ElemSignStrided[int32](dstData, tData, shape, dstStrides, tStrides)
	case []int64:
		dstData := types.GetTensorData[[]int64](result)
		iter.ElemSignStrided[int64](dstData, tData, shape, dstStrides, tStrides)
	case []int:
		dstData := types.GetTensorData[[]int](result)
		iter.ElemSignStrided[int](dstData, tData, shape, dstStrides, tStrides)
	case []int16:
		dstData := types.GetTensorData[[]int16](result)
		iter.ElemSignStrided[int16](dstData, tData, shape, dstStrides, tStrides)
	case []int8:
		dstData := types.GetTensorData[[]int8](result)
		iter.ElemSignStrided[int8](dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Sign: unsupported data type: %T", tData))
	}
	return result
}

// Cos computes element-wise cosine: dst[i] = cos(t[i]) (matches tf.cos).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Cos(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Cos: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemCos(dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Cos: unsupported data type: %T", tData))
	}
	return result
}

// Sin computes element-wise sine: dst[i] = sin(t[i]) (matches tf.sin).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Sin(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Sin: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		fp32.ElemSin(dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Sin: unsupported data type: %T", tData))
	}
	return result
}

// Negative computes element-wise negation: dst[i] = -t[i] (matches tf.negative).
// If dst is nil, operation is in-place (modifies t) and returns t.
// If dst is provided, writes result to dst and returns dst.
func (t Tensor) Negative(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return t
	}

	var result types.Tensor
	if IsNil(dst) {
		result = t
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Negative: destination shape mismatch")
		}
		result = dst
	}

	shape := t.Shape().ToSlice()
	tStrides := t.Strides(nil)
	dstStrides := result.Strides(nil)

	switch tData := t.Data().(type) {
	case []float32:
		dstData := types.GetTensorData[[]float32](result)
		iter.ElemNegativeStrided[float32](dstData, tData, shape, dstStrides, tStrides)
	case []float64:
		dstData := types.GetTensorData[[]float64](result)
		iter.ElemNegativeStrided[float64](dstData, tData, shape, dstStrides, tStrides)
	case []int32:
		dstData := types.GetTensorData[[]int32](result)
		iter.ElemNegativeStrided[int32](dstData, tData, shape, dstStrides, tStrides)
	case []int64:
		dstData := types.GetTensorData[[]int64](result)
		iter.ElemNegativeStrided[int64](dstData, tData, shape, dstStrides, tStrides)
	case []int:
		dstData := types.GetTensorData[[]int](result)
		iter.ElemNegativeStrided[int](dstData, tData, shape, dstStrides, tStrides)
	case []int16:
		dstData := types.GetTensorData[[]int16](result)
		iter.ElemNegativeStrided[int16](dstData, tData, shape, dstStrides, tStrides)
	case []int8:
		dstData := types.GetTensorData[[]int8](result)
		iter.ElemNegativeStrided[int8](dstData, tData, shape, dstStrides, tStrides)
	default:
		panic(fmt.Sprintf("tensor.Negative: unsupported data type: %T", tData))
	}
	return result
}
