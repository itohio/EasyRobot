package eager

import (
	"fmt"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	types1 "github.com/itohio/EasyRobot/x/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// applyUnary runs the contiguous float32 kernel on t, writing into dst (into t itself when dst is nil or empty). Operands
// that are contiguous go straight to the kernel; a strided t or dst (a column view, a transposed view) goes through
// contiguous scratch copies, because the kernel indexes both linearly.
func applyUnary(name string, t Tensor, dst types.Tensor, kernel func(dst, src []float32, n int)) types.Tensor {
	var result types.Tensor
	if dst != nil && !dst.Empty() {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor." + name + ": destination shape mismatch")
		}
		result = dst
	} else {
		result = t // the only path that returns the receiver, and so the only one that boxes it
	}
	size := t.Size()
	if t.IsContiguous() && result.IsContiguous() {
		kernel(types.GetTensorData[[]float32](result), types.GetTensorData[[]float32](t), size)
		return result
	}
	src := New(types.FP32, t.Shape())
	src.Copy(t)
	out := New(types.FP32, t.Shape())
	kernel(types.GetTensorData[[]float32](out), types.GetTensorData[[]float32](src), size)
	result.Copy(out)
	return result
}

// ReLU applies the Rectified Linear Unit activation function: dst[i] = max(0, t[i])
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) ReLU(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	switch t.Data().(type) {
	case []float32:
		return applyUnary("ReLU", t, dst, fp32.ReLU)
	default:
		panic(fmt.Sprintf("tensor.ReLU: unsupported data type: %T", t.Data()))
	}
}

// Sigmoid applies the sigmoid activation function: dst[i] = 1 / (1 + exp(-t[i]))
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) Sigmoid(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	switch t.Data().(type) {
	case []float32:
		return applyUnary("Sigmoid", t, dst, fp32.Sigmoid)
	default:
		panic(fmt.Sprintf("tensor.Sigmoid: unsupported data type: %T", t.Data()))
	}
}

// Tanh applies the hyperbolic tangent activation function: dst[i] = tanh(t[i])
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) Tanh(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	switch t.Data().(type) {
	case []float32:
		return applyUnary("Tanh", t, dst, fp32.Tanh)
	default:
		panic(fmt.Sprintf("tensor.Tanh: unsupported data type: %T", t.Data()))
	}
}

// Softmax applies softmax along the specified dimension of a tensor of any rank: for each position of the other
// dimensions, exp(x - max) / sum(exp(x - max)) over the elements along dim.
// If dst is nil, the receiver is overwritten and returned. Otherwise writes to dst.
func (t Tensor) Softmax(dim int, dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	if dim < 0 || dim >= t.shape.Rank() {
		panic(fmt.Sprintf("tensor.Softmax: dimension %d out of range for shape %v", dim, t.shape))
	}

	switch t.Data().(type) {
	case []float32:
		if dst != nil && !dst.Empty() && !t.Shape().Equal(dst.Shape()) {
			panic(fmt.Sprintf("tensor.Softmax: destination shape mismatch along dim %d: expected %v, got %v", dim, t.Shape(), dst.Shape()))
		}
		if !t.IsContiguous() || (dst != nil && !dst.Empty() && !dst.IsContiguous()) {
			// The kernels below run on the buffers linearly: a strided operand or destination (a column view, a
			// transposed view) is worked on as a contiguous scratch copy and the result is copied back.
			scratch := New(t.DataType(), t.Shape())
			scratch.Copy(t)
			scratch.Softmax(dim, nil)
			var target types.Tensor = t
			if dst != nil && !dst.Empty() {
				target = dst
			}
			return target.Copy(scratch)
		}
		var tData []float32
		var dstData []float32
		var result types.Tensor
		// t's data is taken from t itself: converting a Tensor to a types.Tensor (to pass it to GetTensorData) copies it
		// to the heap, once per call.
		tData = t.float32Data()
		if dst == nil || dst.Empty() {
			dstData = tData
			result = t // Return input tensor when dst is nil
		} else {
			dstData = types.GetTensorData[[]float32](dst)
			result = dst
		}

		softmaxInto(dstData, tData, t.shape, dim)

		return result
	default:
		panic(fmt.Sprintf("tensor.Softmax: unsupported data type: %T", t.Data()))
	}
}

// softmaxInto applies softmax along dim to the contiguous src of the given shape, writing dst (src itself is allowed).
// A vector and a matrix go to the dedicated kernels, which compute the same bits as the general axis kernel in fewer
// instructions; the general kernel takes the other ranks.
func softmaxInto(dst, src []float32, s shape.Shape, dim int) {
	switch s.Rank() {
	case 1:
		fp32.Softmax1D(src, dst, s[0])
	case 2:
		size := s.Size()
		if size == 0 {
			return
		}
		if &dst[0] != &src[0] {
			copy(dst[:size], src[:size]) // the matrix kernels work in place
		}
		if dim == 0 {
			fp32.Softmax2DRows(dst, s[0], s[1])
		} else {
			fp32.Softmax2DCols(dst, s[0], s[1])
		}
	default:
		outer, n, inner := softmaxLane(s, dim)
		fp32.SoftmaxAxis(dst, src, outer, n, inner)
	}
}

// softmaxLane splits a shape at dim into the sizes softmax runs over: outer is the product of the dimensions before
// dim, n the length of dim and inner the product of the dimensions after it.
func softmaxLane(s shape.Shape, dim int) (outer, n, inner int) {
	outer, inner = 1, 1
	for i := 0; i < dim; i++ {
		outer *= s[i]
	}
	for i := dim + 1; i < len(s); i++ {
		inner *= s[i]
	}
	return outer, s[dim], inner
}

// ReLU6 applies ReLU6 activation: result[i] = min(max(t[i], 0), 6) (matches tf.nn.relu6).
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) ReLU6(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	var result types.Tensor
	if dst == nil || dst.Empty() {
		result = t.Clone()
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.ReLU6: destination shape mismatch")
		}
		tData := types.GetTensorData[[]float32](t)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := t.Shape().ToSlice()
		// Use Strides(nil) for read-only operations - returns stored strides directly without copy
		dstStrides := dst.Strides(nil)
		tStrides := t.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
		result = dst
	}

	// ReLU6: min(max(x, 0), 6)
	// First apply ReLU (max(x, 0))
	result.ReLU(result)

	// Then apply min(_, 6) by using Where with condition
	// Create a tensor filled with 6.0 for comparison
	sixTensor := result.Clone().Fill(nil, 6.0)
	// Use Where: result[i] = result[i] < 6 ? result[i] : 6
	condition := result.Less(nil, sixTensor)
	result.Where(result, condition, result, sixTensor)

	if dst == nil || dst.Empty() {
		return result
	}
	return dst
}

// LeakyReLU applies Leaky ReLU activation: result[i] = max(t[i], alpha * t[i]) (matches tf.nn.leaky_relu).
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) LeakyReLU(dst types.Tensor, alpha float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	var result types.Tensor
	if dst == nil || dst.Empty() {
		result = t.Clone()
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.LeakyReLU: destination shape mismatch")
		}
		tData := types.GetTensorData[[]float32](t)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := t.Shape().ToSlice()
		// Use Strides(nil) for read-only operations - returns stored strides directly without copy
		dstStrides := dst.Strides(nil)
		tStrides := t.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
		result = dst
	}

	// LeakyReLU: max(x, alpha * x) = x > 0 ? x : alpha * x
	alphaTensor := result.Clone().ScalarMul(nil, alpha)
	zeroTensor := result.Clone().Fill(nil, 0.0)
	condition := result.Greater(nil, zeroTensor)
	result.Where(result, condition, result, alphaTensor)

	if dst == nil || dst.Empty() {
		return result
	}
	return dst
}

// ELU applies ELU activation: result[i] = t[i] > 0 ? t[i] : alpha * (exp(t[i]) - 1) (matches tf.nn.elu).
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) ELU(dst types.Tensor, alpha float64) types.Tensor {
	if t.shape == nil {
		return nil
	}

	var result types.Tensor
	if dst == nil || dst.Empty() {
		result = t.Clone()
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.ELU: destination shape mismatch")
		}
		tData := types.GetTensorData[[]float32](t)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := t.Shape().ToSlice()
		// Use Strides(nil) for read-only operations - returns stored strides directly without copy
		dstStrides := dst.Strides(nil)
		tStrides := t.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
		result = dst
	}

	// ELU: x > 0 ? x : alpha * (exp(x) - 1)
	zeroTensor := result.Clone().Fill(nil, 0.0)
	condition := result.Greater(nil, zeroTensor)

	// Compute exp(x) - 1 for negative values
	expResult := result.Clone()
	expResult.Exp(expResult)
	expResult.SubScalar(expResult, 1.0)
	expResult.ScalarMul(expResult, alpha)

	result.Where(result, condition, result, expResult)

	if dst == nil || dst.Empty() {
		return result
	}
	return dst
}

// Softplus applies softplus activation: result[i] = log(1 + exp(t[i])) (matches tf.nn.softplus).
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) Softplus(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	var result types.Tensor
	if dst == nil || dst.Empty() {
		result = t.Clone()
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Softplus: destination shape mismatch")
		}
		tData := types.GetTensorData[[]float32](t)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := t.Shape().ToSlice()
		// Use Strides(nil) for read-only operations - returns stored strides directly without copy
		dstStrides := dst.Strides(nil)
		tStrides := t.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
		result = dst
	}

	// Softplus: log(1 + exp(x))
	result.Exp(result)
	result.AddScalar(result, 1.0)
	result.Log(result)

	if dst == nil || dst.Empty() {
		return result
	}
	return dst
}

// Swish applies Swish activation: result[i] = t[i] * sigmoid(t[i]) (matches tf.nn.swish).
// If dst is nil, creates a new tensor. Otherwise writes to dst.
func (t Tensor) Swish(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	var result types.Tensor
	if dst == nil || dst.Empty() {
		result = t.Clone()
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.Swish: destination shape mismatch")
		}
		tData := types.GetTensorData[[]float32](t)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := t.Shape().ToSlice()
		// Use Strides(nil) for read-only operations - returns stored strides directly without copy
		dstStrides := dst.Strides(nil)
		tStrides := t.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
		result = dst
	}

	// Swish: x * sigmoid(x)
	sigmoidResult := result.Clone()
	sigmoidResult.Sigmoid(sigmoidResult)
	result.Multiply(result, sigmoidResult)

	if dst == nil || dst.Empty() {
		return result
	}
	return dst
}

// GELU applies GELU activation: result[i] = t[i] * 0.5 * (1 + erf(t[i]/sqrt(2))) (matches tf.nn.gelu).
// If dst is nil, creates a new tensor. Otherwise writes to dst.
// Uses approximation: GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
func (t Tensor) GELU(dst types.Tensor) types.Tensor {
	if t.shape == nil {
		return nil
	}

	var result types.Tensor
	if dst == nil || dst.Empty() {
		result = t.Clone()
	} else {
		if !t.Shape().Equal(dst.Shape()) {
			panic("tensor.GELU: destination shape mismatch")
		}
		tData := types.GetTensorData[[]float32](t)
		dstData := types.GetTensorData[[]float32](dst)
		shapeSlice := t.Shape().ToSlice()
		// Use Strides(nil) for read-only operations - returns stored strides directly without copy
		dstStrides := dst.Strides(nil)
		tStrides := t.Strides(nil)
		types1.CopyStridedShaped[float32](dstData, tData, shapeSlice, dstStrides, tStrides)
		result = dst
	}

	// GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
	// sqrt(2/π) ≈ 0.7978845608
	// 0.044715 * x^3
	x3 := result.Clone()
	x3.Pow(x3, 3.0)
	x3.ScalarMul(x3, 0.044715)

	// x + 0.044715 * x^3
	inner := result.Clone()
	inner.Add(inner, x3)

	// sqrt(2/π) * (x + 0.044715 * x^3)
	inner.ScalarMul(inner, 0.7978845608)

	// tanh(...)
	inner.Tanh(inner)

	// 1 + tanh(...)
	inner.AddScalar(inner, 1.0)

	// 0.5 * x * (1 + tanh(...))
	result.Multiply(result, inner)
	result.ScalarMul(result, 0.5)

	if dst == nil || dst.Empty() {
		return result
	}
	return dst
}
