package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// BenchmarkTensorPool2D_Destination times the pooling kernels on contiguous input with a destination: the path that
// tests the strides of its tensors before running.
func BenchmarkTensorPool2D_Destination(b *testing.B) {
	in := makeBenchTensor(shape.NewShape(8, 16, 32, 32))
	dst := New(types.FP32, shape.NewShape(8, 16, 16, 16))
	k, s, p := []int{2, 2}, []int{2, 2}, []int{0, 0}
	b.Run("MaxPool2D_8x16x32x32", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			in.MaxPool2D(dst, k, s, p)
		}
	})
	b.Run("AvgPool2D_8x16x32x32", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			in.AvgPool2D(dst, k, s, p)
		}
	})
}
