package gocv

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// Conv1D is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Conv1D".
func (t Tensor) Conv1D(dst types.Tensor, kernel, bias types.Tensor, stride, padding int) types.Tensor {
	panicUnsupported("Conv1D")
	return nil
}

// Conv2D is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Conv2D".
func (t Tensor) Conv2D(dst types.Tensor, kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	panicUnsupported("Conv2D")
	return nil
}

// Conv2DTransposed is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "Conv2DTransposed".
func (t Tensor) Conv2DTransposed(dst types.Tensor, kernel, bias types.Tensor, stride, padding []int) types.Tensor {
	panicUnsupported("Conv2DTransposed")
	return nil
}

// Conv2DKernelGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "Conv2DKernelGrad".
func (t Tensor) Conv2DKernelGrad(dst types.Tensor, outputGrad, kernel types.Tensor, stride, padding []int) types.Tensor {
	panicUnsupported("Conv2DKernelGrad")
	return nil
}

// Conv1DKernelGrad is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "Conv1DKernelGrad".
func (t Tensor) Conv1DKernelGrad(dst types.Tensor, outputGrad, kernel types.Tensor, stride, padding int) types.Tensor {
	panicUnsupported("Conv1DKernelGrad")
	return nil
}

// Im2Col is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Im2Col".
func (t Tensor) Im2Col(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panicUnsupported("Im2Col")
	return nil
}

// Col2Im is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "Col2Im".
func (t Tensor) Col2Im(dst types.Tensor, outputShape, kernelSize, stride, padding []int) types.Tensor {
	panicUnsupported("Col2Im")
	return nil
}
