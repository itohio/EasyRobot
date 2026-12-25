package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/types/shape"
)

var atSink float64

// BenchmarkAt measures element reads of an FP32 tensor: by multi-dimensional index (the strided path) and by linear
// index, plus SetAt by multi-dimensional index.
func BenchmarkAt(b *testing.B) {
	x := makeBenchTensor(shape.NewShape(64, 64))
	b.Run("2D", func(b *testing.B) {
		b.ReportAllocs()
		var s float64
		for i := 0; i < b.N; i++ {
			s += x.At(i&63, (i>>6)&63)
		}
		atSink = s
	})
	b.Run("linear", func(b *testing.B) {
		b.ReportAllocs()
		var s float64
		for i := 0; i < b.N; i++ {
			s += x.At(i & 4095)
		}
		atSink = s
	})
	b.Run("SetAt2D", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			x.SetAt(1.5, i&63, (i>>6)&63)
		}
	})
}
