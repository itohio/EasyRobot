package mat

import (
	"fmt"
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

var mulSink matTypes.Matrix

// BenchmarkSliceMul times Matrix.Mul of n x n matrices into a contiguous receiver (the path that uses the receiver's
// storage as it is), into a receiver whose rows are strided in one array, and into one that is also an operand.
func BenchmarkSliceMul(b *testing.B) {
	for _, n := range []int{2, 4, 8, 16} {
		a, bb := New(n, n), New(n, n)
		for i := 0; i < n; i++ {
			for j := 0; j < n; j++ {
				a[i][j], bb[i][j] = float32(i+j), float32(i-j)
			}
		}
		strided := make(Matrix, n)
		back := make([]float32, n*(n+3))
		for i := range strided {
			strided[i] = back[i*(n+3) : i*(n+3)+n]
		}
		for _, c := range []struct {
			name string
			dst  Matrix
		}{{"contiguous", New(n, n)}, {"strided", strided}} {
			b.Run(fmt.Sprintf("%dx%d/%s", n, n, c.name), func(b *testing.B) {
				b.ReportAllocs()
				for i := 0; i < b.N; i++ {
					mulSink = c.dst.Mul(a, bb)
				}
			})
		}
	}
}

func BenchmarkMatrix3x4Mul(b *testing.B) {
	var a, c matTypes.Matrix = seq3x4(1), seq4x4(2)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		mulSink = Matrix3x4{}.Mul(a, c)
	}
}

func BenchmarkMatrix4x3Mul(b *testing.B) {
	var a, c matTypes.Matrix = seq4x3(1), Matrix3x3{{2, 0, 1}, {1, 3, 0}, {0, 1, 4}}
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		mulSink = Matrix4x3{}.Mul(a, c)
	}
}
