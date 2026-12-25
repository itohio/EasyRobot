package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

var dataSink any

// BenchmarkTensorData times Tensor.Data, which every operation calls a few times, for a tensor that starts at its buffer's
// start (every tensor but a view) and for a view with an offset; and BenchmarkTensorCopySmall times the smallest
// operation that goes through it.
func BenchmarkTensorData(b *testing.B) {
	t := New(types.FP32, shape.NewShape(4, 4))
	view := New(types.FP32, shape.NewShape(8, 4)).Slice(nil, 0, 4, 4).(Tensor)
	b.Run("offset 0", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			dataSink = t.Data()
		}
	})
	b.Run("view", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			dataSink = view.Data()
		}
	})
}

func BenchmarkTensorCopySmall(b *testing.B) {
	dst, src := New(types.FP32, shape.NewShape(4, 4)), makeBenchTensor(shape.NewShape(4, 4))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		dst.Copy(src)
	}
}
