package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

var hotSink matTypes.Matrix

func hot4x4(seed float32) Matrix4x4 {
	var m Matrix4x4
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*4+j)
		}
	}
	return m
}

func hot3x4(seed float32) Matrix3x4 {
	var m Matrix3x4
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*4+j)
		}
	}
	return m
}

func hot4x3(seed float32) Matrix4x3 {
	var m Matrix4x3
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*3+j)
		}
	}
	return m
}

// The hot methods of the fixed-size types are called as they are in the filters: the receiver by value, the
// operand through the matTypes.Matrix interface. Each has its own Benchmark so that -bench selects it by name.
func BenchmarkMatrix4x4Add(b *testing.B) {
	m, o := hot4x4(1), hot4x4(2)
	var arg matTypes.Matrix = o
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Add(arg)
	}
}

func BenchmarkMatrix4x4Transpose(b *testing.B) {
	m, o := hot4x4(1), hot4x4(2)
	var arg matTypes.Matrix = o
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Transpose(arg)
	}
}

func BenchmarkMatrix4x4Mul(b *testing.B) {
	m, l, r := hot4x4(1), hot4x4(2), hot4x4(3)
	var left, right matTypes.Matrix = l, r
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Mul(left, right)
	}
}

func BenchmarkMatrix3x4Add(b *testing.B) {
	m, o := hot3x4(1), hot3x4(2)
	var arg matTypes.Matrix = o
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Add(arg)
	}
}

func BenchmarkMatrix4x3Add(b *testing.B) {
	m, o := hot4x3(1), hot4x3(2)
	var arg matTypes.Matrix = o
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Add(arg)
	}
}

// The same calls with the operand a value at the call, as `m.Add(o)` is written: a parameter that escapes makes
// the conversion to the interface allocate.
func BenchmarkMatrix4x4AddValue(b *testing.B) {
	m, o := hot4x4(1), hot4x4(2)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Add(o)
	}
}

func BenchmarkMatrix4x4MulValue(b *testing.B) {
	m, l, r := hot4x4(1), hot4x4(2), hot4x4(3)
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Mul(l, r)
	}
}

func BenchmarkMatrix3x3Add(b *testing.B) {
	var m, o Matrix3x3
	for i := range m {
		for j := range m[i] {
			m[i][j], o[i][j] = float32(i+j), float32(i*j)
		}
	}
	var arg matTypes.Matrix = o
	b.ReportAllocs()
	for i := 0; i < b.N; i++ {
		hotSink = m.Add(arg)
	}
}
