package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// BenchmarkTensorSoftmaxGrad runs the softmax gradient for the shapes of BenchmarkTensorSoftmax_*: a vector, and a
// matrix along each of its dimensions, with a destination and into the output tensor's own storage (nil destination
// allocates the result).
func BenchmarkTensorSoftmaxGrad(b *testing.B) {
	for _, c := range []struct {
		name  string
		shape shape.Shape
		dim   int
	}{
		{"1D_1000", shape.NewShape(1000), 0},
		{"2D_100x50_dim0", shape.NewShape(100, 50), 0},
		{"2D_100x50_dim1", shape.NewShape(100, 50), 1},
	} {
		out := makeBenchTensor(c.shape)
		out.Softmax(c.dim, nil)
		grad := makeBenchTensor(c.shape)
		dst := New(types.FP32, c.shape)
		b.Run(c.name+"/dst", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				out.SoftmaxGrad(dst, grad, c.dim)
			}
		})
		b.Run(c.name+"/new", func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				out.SoftmaxGrad(nil, grad, c.dim)
			}
		})
	}
}
