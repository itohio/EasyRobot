package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// BenchmarkTensorReshape_Contiguous times Reshape of a contiguous float32 tensor: as a view and into a destination.
func BenchmarkTensorReshape_Contiguous(b *testing.B) {
	t := makeBenchTensor(shape.NewShape(64, 256))
	dst := New(types.FP32, shape.NewShape(256, 64))
	b.Run("view_64x256_to_256x64", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			dataSink = t.Reshape(nil, shape.NewShape(256, 64))
		}
	})
	b.Run("dst_64x256_to_256x64", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			t.Reshape(dst, shape.NewShape(256, 64))
		}
	})
}
