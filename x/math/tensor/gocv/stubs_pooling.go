package gocv

import "github.com/itohio/EasyRobot/x/math/tensor/types"

// MaxPool2D is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "MaxPool2D".
func (t Tensor) MaxPool2D(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panicUnsupported("MaxPool2D")
	return nil
}

// MaxPool2DWithIndices is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that
// names the operation "MaxPool2DWithIndices".
func (t Tensor) MaxPool2DWithIndices(dst types.Tensor, indicesDst types.Tensor, kernelSize, stride, padding []int) (types.Tensor, types.Tensor) {
	panicUnsupported("MaxPool2DWithIndices")
	return nil, nil
}

// MaxPool2DBackward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "MaxPool2DBackward".
func (t Tensor) MaxPool2DBackward(dst types.Tensor, gradOutput, indices types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panicUnsupported("MaxPool2DBackward")
	return nil
}

// AvgPool2D is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names the
// operation "AvgPool2D".
func (t Tensor) AvgPool2D(dst types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panicUnsupported("AvgPool2D")
	return nil
}

// AvgPool2DBackward is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "AvgPool2DBackward".
func (t Tensor) AvgPool2DBackward(dst types.Tensor, gradOutput types.Tensor, kernelSize, stride, padding []int) types.Tensor {
	panicUnsupported("AvgPool2DBackward")
	return nil
}

// GlobalAvgPool2D is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "GlobalAvgPool2D".
func (t Tensor) GlobalAvgPool2D(dst types.Tensor) types.Tensor {
	panicUnsupported("GlobalAvgPool2D")
	return nil
}

// AdaptiveAvgPool2D is not implemented by the gocv backend: it panics with an error wrapping ErrUnsupported that names
// the operation "AdaptiveAvgPool2D".
func (t Tensor) AdaptiveAvgPool2D(dst types.Tensor, outputSize []int) types.Tensor {
	panicUnsupported("AdaptiveAvgPool2D")
	return nil
}
