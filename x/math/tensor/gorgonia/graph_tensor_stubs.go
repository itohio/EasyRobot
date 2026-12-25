package gorgonia

import (
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// This file contains stub implementations for operations not yet implemented
// for GraphTensor. These will be implemented as needed.

// Manipulation operations

// Slice is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Slice(dst types.Tensor, axis, start, end int) types.Tensor {
	panic("gorgonia.GraphTensor.Slice: not yet implemented")
}

// Permute is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Permute(dst types.Tensor, dims []int) types.Tensor {
	panic("gorgonia.GraphTensor.Permute: not yet implemented")
}

// BroadcastTo is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) BroadcastTo(dst types.Tensor, shape shape.Shape) types.Tensor {
	panic("gorgonia.GraphTensor.BroadcastTo: not yet implemented")
}

// FillFunc is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) FillFunc(dst types.Tensor, fn func() float64) types.Tensor {
	panic("gorgonia.GraphTensor.FillFunc: not yet implemented")
}

// Pad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Pad(dst types.Tensor, padding []int, value float64) types.Tensor {
	panic("gorgonia.GraphTensor.Pad: not yet implemented")
}

// Unpad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Unpad(dst types.Tensor, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.Unpad: not yet implemented")
}

// Comparison operations

// Equal is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Equal(dst types.Tensor, other types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Equal: not yet implemented")
}

// Greater is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Greater(dst types.Tensor, other types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Greater: not yet implemented")
}

// Less is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Less(dst types.Tensor, other types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Less: not yet implemented")
}

// NotEqual is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) NotEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.NotEqual: not yet implemented")
}

// GreaterEqual is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) GreaterEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.GreaterEqual: not yet implemented")
}

// LessEqual is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) LessEqual(dst types.Tensor, other types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.LessEqual: not yet implemented")
}

// EqualScalar is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) EqualScalar(dst types.Tensor, value float64) types.Tensor {
	panic("gorgonia.GraphTensor.EqualScalar: not yet implemented")
}

// NotEqualScalar is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) NotEqualScalar(dst types.Tensor, value float64) types.Tensor {
	panic("gorgonia.GraphTensor.NotEqualScalar: not yet implemented")
}

// GreaterScalar is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) GreaterScalar(dst types.Tensor, value float64) types.Tensor {
	panic("gorgonia.GraphTensor.GreaterScalar: not yet implemented")
}

// LessScalar is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) LessScalar(dst types.Tensor, value float64) types.Tensor {
	panic("gorgonia.GraphTensor.LessScalar: not yet implemented")
}

// GreaterEqualScalar is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) GreaterEqualScalar(dst types.Tensor, value float64) types.Tensor {
	panic("gorgonia.GraphTensor.GreaterEqualScalar: not yet implemented")
}

// LessEqualScalar is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) LessEqualScalar(dst types.Tensor, value float64) types.Tensor {
	panic("gorgonia.GraphTensor.LessEqualScalar: not yet implemented")
}

// Where is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Where(condition, ifTrue, dst types.Tensor, ifFalse types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Where: not yet implemented")
}

// Unary operations

// Sign is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Sign(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Sign: not yet implemented")
}

// Cos is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Cos(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Cos: not yet implemented")
}

// Sin is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Sin(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Sin: not yet implemented")
}

// Reduction operations

// ReduceSum is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) ReduceSum(dst types.Tensor, dims []int) types.Tensor {
	return gt.Sum(dst, dims)
}

// Mean is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Mean(dst types.Tensor, dims []int) types.Tensor {
	panic("gorgonia.GraphTensor.Mean: not yet implemented")
}

// ReduceMean returns Mean(dst, dims), so it panics: Mean is a stub, GraphTensor does not implement it yet.
func (gt *GraphTensor) ReduceMean(dst types.Tensor, dims []int) types.Tensor {
	return gt.Mean(dst, dims)
}

// Max is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Max(dst types.Tensor, dims []int) types.Tensor {
	panic("gorgonia.GraphTensor.Max: not yet implemented")
}

// ReduceMax returns Max(dst, dims), so it panics: Max is a stub, GraphTensor does not implement it yet.
func (gt *GraphTensor) ReduceMax(dst types.Tensor, dims []int) types.Tensor {
	return gt.Max(dst, dims)
}

// Min is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Min(dst types.Tensor, dims []int) types.Tensor {
	panic("gorgonia.GraphTensor.Min: not yet implemented")
}

// ReduceMin returns Min(dst, dims), so it panics: Min is a stub, GraphTensor does not implement it yet.
func (gt *GraphTensor) ReduceMin(dst types.Tensor, dims []int) types.Tensor {
	return gt.Min(dst, dims)
}

// ArgMax is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) ArgMax(dst types.Tensor, dim int) types.Tensor {
	panic("gorgonia.GraphTensor.ArgMax: not yet implemented")
}

// ArgMin is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) ArgMin(dst types.Tensor, dim int) types.Tensor {
	panic("gorgonia.GraphTensor.ArgMin: not yet implemented")
}

// Linear algebra

// MatMulTransposed is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) MatMulTransposed(dst types.Tensor, other types.Tensor, transA, transB bool) types.Tensor {
	panic("gorgonia.GraphTensor.MatMulTransposed: not yet implemented")
}

// MatVecMulTransposed is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) MatVecMulTransposed(a types.Tensor, x, dst types.Tensor, alpha, beta float64) types.Tensor {
	panic("gorgonia.GraphTensor.MatVecMulTransposed: not yet implemented")
}

// Dot is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Dot(other types.Tensor) float64 {
	panic("gorgonia.GraphTensor.Dot: not yet implemented")
}

// Tensordot is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Tensordot(other types.Tensor) float64 {
	panic("gorgonia.GraphTensor.Tensordot: not yet implemented")
}

// Norm is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Norm(p int) float64 {
	panic("gorgonia.GraphTensor.Norm: not yet implemented")
}

// L2Normalize is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) L2Normalize(dst types.Tensor, dim int) types.Tensor {
	panic("gorgonia.GraphTensor.L2Normalize: not yet implemented")
}

// Normalize is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Normalize(dst types.Tensor, dim int) types.Tensor {
	panic("gorgonia.GraphTensor.Normalize: not yet implemented")
}

// AddScaled is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) AddScaled(dst types.Tensor, other types.Tensor, alpha float64) types.Tensor {
	panic("gorgonia.GraphTensor.AddScaled: not yet implemented")
}

// ScatterAdd is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) ScatterAdd(dst types.Tensor, indices, updates types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.ScatterAdd: not yet implemented")
}

// Normalizations

// BatchNormForward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) BatchNormForward(gamma, beta, dst types.Tensor, epsilon float64) types.Tensor {
	panic("gorgonia.GraphTensor.BatchNormForward: not yet implemented")
}

// BatchNormGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) BatchNormGrad(dout, input, gamma, runningMean, runningVar, dstDx types.Tensor, epsilon float64) (types.Tensor, types.Tensor, types.Tensor) {
	panic("gorgonia.GraphTensor.BatchNormGrad: not yet implemented")
}

// LayerNormForward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) LayerNormForward(gamma, beta, dst types.Tensor, epsilon float64) types.Tensor {
	panic("gorgonia.GraphTensor.LayerNormForward: not yet implemented")
}

// LayerNormGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) LayerNormGrad(dout, input, gamma, mean, var_, dstDx types.Tensor, epsilon float64) (types.Tensor, types.Tensor, types.Tensor) {
	panic("gorgonia.GraphTensor.LayerNormGrad: not yet implemented")
}

// RMSNormForward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) RMSNormForward(gamma, dst types.Tensor, epsilon float64) types.Tensor {
	panic("gorgonia.GraphTensor.RMSNormForward: not yet implemented")
}

// RMSNormGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) RMSNormGrad(dout, input, gamma, rms, dstDx types.Tensor, epsilon float64) (types.Tensor, types.Tensor) {
	panic("gorgonia.GraphTensor.RMSNormGrad: not yet implemented")
}

// InstanceNorm2D is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) InstanceNorm2D(gamma, beta, dst types.Tensor, epsilon float64) types.Tensor {
	panic("gorgonia.GraphTensor.InstanceNorm2D: not yet implemented")
}

// InstanceNorm2DGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) InstanceNorm2DGrad(dout, input, gamma, mean, var_, dstDx types.Tensor, epsilon float64) (types.Tensor, types.Tensor, types.Tensor) {
	panic("gorgonia.GraphTensor.InstanceNorm2DGrad: not yet implemented")
}

// GroupNormForward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) GroupNormForward(gamma, beta, dst types.Tensor, numGroups int, epsilon float64) types.Tensor {
	panic("gorgonia.GraphTensor.GroupNormForward: not yet implemented")
}

// GroupNormGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) GroupNormGrad(dout, input, gamma, mean, var_, dstDx types.Tensor, numGroups int, epsilon float64) (types.Tensor, types.Tensor, types.Tensor) {
	panic("gorgonia.GraphTensor.GroupNormGrad: not yet implemented")
}

// Activations

// ReLU6 is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) ReLU6(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.ReLU6: not yet implemented")
}

// ELU is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) ELU(dst types.Tensor, alpha float64) types.Tensor {
	panic("gorgonia.GraphTensor.ELU: not yet implemented")
}

// Softplus is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Softplus(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Softplus: not yet implemented")
}

// Swish is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Swish(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.Swish: not yet implemented")
}

// GELU is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) GELU(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.GELU: not yet implemented")
}

// ReLUGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) ReLUGrad(grad, dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.ReLUGrad: not yet implemented")
}

// SigmoidGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) SigmoidGrad(grad, dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.SigmoidGrad: not yet implemented")
}

// TanhGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) TanhGrad(grad, dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.TanhGrad: not yet implemented")
}

// SoftmaxGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) SoftmaxGrad(grad, dst types.Tensor, dim int) types.Tensor {
	panic("gorgonia.GraphTensor.SoftmaxGrad: not yet implemented")
}

// Convolutions

// Conv1D is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Conv1D(dst, kernel, bias types.Tensor, stride, padding int) types.Tensor {
	panic("gorgonia.GraphTensor.Conv1D: not yet implemented")
}

// Conv2DTransposed is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Conv2DTransposed(dst, kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.Conv2DTransposed: not yet implemented")
}

// Conv2DKernelGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Conv2DKernelGrad(dst, input, gradOutput types.Tensor, stride, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.Conv2DKernelGrad: not yet implemented")
}

// Conv1DKernelGrad is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Conv1DKernelGrad(dst, input, gradOutput types.Tensor, stride, padding int) types.Tensor {
	panic("gorgonia.GraphTensor.Conv1DKernelGrad: not yet implemented")
}

// Im2Col is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Im2Col(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.Im2Col: not yet implemented")
}

// Col2Im is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) Col2Im(dst types.Tensor, outputSize, kernelSize, stride, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.Col2Im: not yet implemented")
}

// Pooling

// MaxPool2DWithIndices is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) MaxPool2DWithIndices(dst, indices types.Tensor, kernelSize, stride, padding []int) (types.Tensor, types.Tensor) {
	panic("gorgonia.GraphTensor.MaxPool2DWithIndices: not yet implemented")
}

// MaxPool2DBackward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) MaxPool2DBackward(dst, input, gradOutput types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.MaxPool2DBackward: not yet implemented")
}

// AvgPool2D is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) AvgPool2D(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.AvgPool2D: not yet implemented")
}

// AvgPool2DBackward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) AvgPool2DBackward(dst, gradOutput types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panic("gorgonia.GraphTensor.AvgPool2DBackward: not yet implemented")
}

// GlobalAvgPool2D is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) GlobalAvgPool2D(dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.GlobalAvgPool2D: not yet implemented")
}

// AdaptiveAvgPool2D is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) AdaptiveAvgPool2D(dst types.Tensor, outputSize []int) types.Tensor {
	panic("gorgonia.GraphTensor.AdaptiveAvgPool2D: not yet implemented")
}

// Dropout

// DropoutForward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) DropoutForward(mask, dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.DropoutForward: not yet implemented")
}

// DropoutMask is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) DropoutMask(p, scale float64, rng types.RNG) types.Tensor {
	panic("gorgonia.GraphTensor.DropoutMask: not yet implemented")
}

// DropoutBackward is a stub: it panics, GraphTensor does not implement it yet.
func (gt *GraphTensor) DropoutBackward(grad, mask, dst types.Tensor) types.Tensor {
	panic("gorgonia.GraphTensor.DropoutBackward: not yet implemented")
}
