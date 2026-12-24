package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

var benchSink matTypes.Matrix

// The calls below go through the matTypes.Matrix and vecTypes.Quaternion interfaces with values, as the fixed
// types are used where the type is known; each result is kept in benchSink so that the call is not removed. The
// Orientation cases are timed with the quaternion boxed once outside the loop, and with a value boxed at each call,
// which is where a parameter that escapes costs an allocation.
func BenchmarkFixedArgs(b *testing.B) {
	m4, a4, b4 := seq4x4(1), seq4x4(2), seq4x4(3)
	m34, a34 := seq3x4(1), seq3x4(2)
	d4 := vec.Vector4D{1, 2, 3, 4}
	q := vec.Quaternion{0.1, 0.2, 0.3, 0.9}
	var ma, mb matTypes.Matrix = a4, b4
	var mc matTypes.Matrix = a34
	var qi vecTypes.Quaternion = q
	for _, c := range []struct {
		name string
		f    func() matTypes.Matrix
	}{
		{"Matrix4x4.Transpose", func() matTypes.Matrix { return m4.Transpose(ma) }},
		{"Matrix4x4.Add", func() matTypes.Matrix { return m4.Add(ma) }},
		{"Matrix4x4.Mul", func() matTypes.Matrix { return m4.Mul(ma, mb) }},
		{"Matrix4x4.MulDiag", func() matTypes.Matrix { return m4.MulDiag(ma, d4) }},
		{"Matrix3x4.Add", func() matTypes.Matrix { return m34.Add(mc) }},
		{"Matrix3x3.Orientation", func() matTypes.Matrix { return Matrix3x3{}.Orientation(qi) }},
		{"Matrix4x4.Orientation", func() matTypes.Matrix { return Matrix4x4{}.Orientation(qi) }},
		{"Matrix3x3.Orientation (pointer)", func() matTypes.Matrix { return Matrix3x3{}.Orientation(&q) }},
		{"Matrix3x3.Orientation (value at the call)", func() matTypes.Matrix { return Matrix3x3{}.Orientation(q) }},
		{"Matrix4x4.Orientation (value at the call)", func() matTypes.Matrix { return Matrix4x4{}.Orientation(q) }},
	} {
		b.Run(c.name, func(b *testing.B) {
			b.ReportAllocs()
			for i := 0; i < b.N; i++ {
				benchSink = c.f()
			}
		})
	}
}
