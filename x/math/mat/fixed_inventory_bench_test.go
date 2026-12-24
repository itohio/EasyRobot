package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// The allocation inventory of the fixed-size types (ER-MAT-ZEROALLOC-1): every method that takes or returns
// a matrix or a vector, with the receiver by value as the filters call it, and each case in two ways. "sink"
// stores the result in a package variable, so it is boxed in the interface the method returns and must be on
// the heap: what the exported signature forces. "local" asserts the result back to its concrete type at once, as
// a caller that knows the type does, so the box lives on the stack if the method is inlined and the operands
// do not escape. A matrix operand is given three ways: boxed once outside the loop ("iface"), as a value at the
// call ("value") and as a pointer ("ptr"). Run: go test -run '^$' -bench Inventory -benchmem ./x/math/mat

var (
	invMatSink matTypes.Matrix
	invVecSink vecTypes.Vector
	invAccF    float32
	invAccI    int
)

func invFill2x2(seed float32) Matrix2x2 {
	var m Matrix2x2
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*4+j)
		}
	}
	return m
}

func invFill3x3(seed float32) Matrix3x3 {
	var m Matrix3x3
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*4+j)
		}
	}
	return m
}

func invFill4x4(seed float32) Matrix4x4 {
	var m Matrix4x4
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*4+j)
		}
	}
	return m
}

func invFill3x4(seed float32) Matrix3x4 {
	var m Matrix3x4
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*4+j)
		}
	}
	return m
}

func invFill4x3(seed float32) Matrix4x3 {
	var m Matrix4x3
	for i := range m {
		for j := range m[i] {
			m[i][j] = seed + float32(i*4+j)
		}
	}
	return m
}

func BenchmarkInventory2x2(b *testing.B) {
	m := invFill2x2(1)
	o := invFill2x2(2)
	mulL, mulR := invFill2x2(2), invFill2x2(3)
	var io matTypes.Matrix = o
	var iL, iR matTypes.Matrix = mulL, mulR

	vIn, vtIn := vec.Vector2D{1, 2}, vec.Vector2D{1, 2}
	var ivIn, ivtIn vecTypes.Vector = vIn, vtIn

	_, _, _, _, _ = io, iL, iR, ivIn, ivtIn
	b.Run("Add/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(io)
		}
	})
	b.Run("Add/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(io).(Matrix2x2)[0][0]
		}
	})
	b.Run("Add/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(o)
		}
	})
	b.Run("Add/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(o).(Matrix2x2)[0][0]
		}
	})
	b.Run("Add/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(&o)
		}
	})
	b.Run("Add/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(&o).(Matrix2x2)[0][0]
		}
	})
	b.Run("Sub/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(io)
		}
	})
	b.Run("Sub/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(io).(Matrix2x2)[0][0]
		}
	})
	b.Run("Sub/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(o)
		}
	})
	b.Run("Sub/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(o).(Matrix2x2)[0][0]
		}
	})
	b.Run("Sub/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(&o)
		}
	})
	b.Run("Sub/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(&o).(Matrix2x2)[0][0]
		}
	})
	b.Run("Transpose/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(io)
		}
	})
	b.Run("Transpose/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(io).(Matrix2x2)[0][0]
		}
	})
	b.Run("Transpose/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(o)
		}
	})
	b.Run("Transpose/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(o).(Matrix2x2)[0][0]
		}
	})
	b.Run("Transpose/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(&o)
		}
	})
	b.Run("Transpose/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(&o).(Matrix2x2)[0][0]
		}
	})
	b.Run("Mul/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(iL, iR)
		}
	})
	b.Run("Mul/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(iL, iR).(Matrix2x2)[0][0]
		}
	})
	b.Run("Mul/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(mulL, mulR)
		}
	})
	b.Run("Mul/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(mulL, mulR).(Matrix2x2)[0][0]
		}
	})
	b.Run("Mul/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(&mulL, &mulR)
		}
	})
	b.Run("Mul/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(&mulL, &mulR).(Matrix2x2)[0][0]
		}
	})
	ivDiag := vecTypes.Vector(vec.Vector2D{1, 2})
	b.Run("MulDiag/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(io, ivDiag)
		}
	})
	b.Run("MulDiag/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(io, ivDiag).(Matrix2x2)[0][0]
		}
	})
	b.Run("MulDiag/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(o, ivDiag)
		}
	})
	b.Run("MulDiag/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(o, ivDiag).(Matrix2x2)[0][0]
		}
	})
	b.Run("MulDiag/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(&o, ivDiag)
		}
	})
	b.Run("MulDiag/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(&o, ivDiag).(Matrix2x2)[0][0]
		}
	})
	b.Run("MulC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulC(2)
		}
	})
	b.Run("MulC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulC(2).(Matrix2x2)[0][0]
		}
	})
	b.Run("DivC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.DivC(2)
		}
	})
	b.Run("DivC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.DivC(2).(Matrix2x2)[0][0]
		}
	})
	b.Run("Clone/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Clone()
		}
	})
	b.Run("Clone/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Clone().(Matrix2x2)[0][0]
		}
	})
	b.Run("Eye/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Eye()
		}
	})
	b.Run("Eye/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Eye().(Matrix2x2)[0][0]
		}
	})
	b.Run("MulVec/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(ivIn, nil)
		}
	})
	b.Run("MulVec/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(ivIn, nil).(vec.Vector2D)[0]
		}
	})
	b.Run("MulVec/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(vIn, nil)
		}
	})
	b.Run("MulVec/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(vIn, nil).(vec.Vector2D)[0]
		}
	})
	b.Run("MulVecT/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(ivtIn, nil)
		}
	})
	b.Run("MulVecT/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(ivtIn, nil).(vec.Vector2D)[0]
		}
	})
	b.Run("MulVecT/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(vtIn, nil)
		}
	})
	b.Run("MulVecT/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(vtIn, nil).(vec.Vector2D)[0]
		}
	})
	b.Run("Row/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Row(1)
		}
	})
	b.Run("Row/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Row(1).(vec.Vector2D)[0]
		}
	})
	b.Run("Col/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Col(1, nil)
		}
	})
	b.Run("Col/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Col(1, nil).(vec.Vector2D)[0]
		}
	})
	b.Run("Diagonal/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Diagonal(nil)
		}
	})
	b.Run("Diagonal/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Diagonal(nil).(vec.Vector2D)[0]
		}
	})
	b.Run("Det/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Det()
		}
	})
	b.Run("Inverse/ptr", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			var d Matrix2x2
			if m.Inverse(&d) == nil {
				invAccF += d[0][0]
			}
		}
	})
	b.Run("Rank/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccI += m.Rank()
		}
	})
	b.Run("Flat/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Flat()[0]
		}
	})
}

func BenchmarkInventory3x3(b *testing.B) {
	m := invFill3x3(1)
	o := invFill3x3(2)
	mulL, mulR := invFill3x3(2), invFill3x3(3)
	var io matTypes.Matrix = o
	var iL, iR matTypes.Matrix = mulL, mulR

	vIn, vtIn := vec.Vector3D{1, 2, 3}, vec.Vector3D{1, 2, 3}
	var ivIn, ivtIn vecTypes.Vector = vIn, vtIn

	_, _, _, _, _ = io, iL, iR, ivIn, ivtIn
	b.Run("Add/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(io)
		}
	})
	b.Run("Add/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(io).(Matrix3x3)[0][0]
		}
	})
	b.Run("Add/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(o)
		}
	})
	b.Run("Add/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(o).(Matrix3x3)[0][0]
		}
	})
	b.Run("Add/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(&o)
		}
	})
	b.Run("Add/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(&o).(Matrix3x3)[0][0]
		}
	})
	b.Run("Sub/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(io)
		}
	})
	b.Run("Sub/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(io).(Matrix3x3)[0][0]
		}
	})
	b.Run("Sub/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(o)
		}
	})
	b.Run("Sub/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(o).(Matrix3x3)[0][0]
		}
	})
	b.Run("Sub/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(&o)
		}
	})
	b.Run("Sub/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(&o).(Matrix3x3)[0][0]
		}
	})
	b.Run("Transpose/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(io)
		}
	})
	b.Run("Transpose/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(io).(Matrix3x3)[0][0]
		}
	})
	b.Run("Transpose/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(o)
		}
	})
	b.Run("Transpose/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(o).(Matrix3x3)[0][0]
		}
	})
	b.Run("Transpose/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(&o)
		}
	})
	b.Run("Transpose/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(&o).(Matrix3x3)[0][0]
		}
	})
	b.Run("Mul/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(iL, iR)
		}
	})
	b.Run("Mul/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(iL, iR).(Matrix3x3)[0][0]
		}
	})
	b.Run("Mul/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(mulL, mulR)
		}
	})
	b.Run("Mul/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(mulL, mulR).(Matrix3x3)[0][0]
		}
	})
	b.Run("Mul/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(&mulL, &mulR)
		}
	})
	b.Run("Mul/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(&mulL, &mulR).(Matrix3x3)[0][0]
		}
	})
	ivDiag := vecTypes.Vector(vec.Vector3D{1, 2, 3})
	b.Run("MulDiag/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(io, ivDiag)
		}
	})
	b.Run("MulDiag/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(io, ivDiag).(Matrix3x3)[0][0]
		}
	})
	b.Run("MulDiag/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(o, ivDiag)
		}
	})
	b.Run("MulDiag/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(o, ivDiag).(Matrix3x3)[0][0]
		}
	})
	b.Run("MulDiag/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(&o, ivDiag)
		}
	})
	b.Run("MulDiag/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(&o, ivDiag).(Matrix3x3)[0][0]
		}
	})
	b.Run("MulC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulC(2)
		}
	})
	b.Run("MulC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulC(2).(Matrix3x3)[0][0]
		}
	})
	b.Run("DivC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.DivC(2)
		}
	})
	b.Run("DivC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.DivC(2).(Matrix3x3)[0][0]
		}
	})
	b.Run("Clone/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Clone()
		}
	})
	b.Run("Clone/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Clone().(Matrix3x3)[0][0]
		}
	})
	b.Run("Eye/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Eye()
		}
	})
	b.Run("Eye/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Eye().(Matrix3x3)[0][0]
		}
	})
	b.Run("MulVec/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(ivIn, nil)
		}
	})
	b.Run("MulVec/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(ivIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("MulVec/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(vIn, nil)
		}
	})
	b.Run("MulVec/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(vIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("MulVecT/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(ivtIn, nil)
		}
	})
	b.Run("MulVecT/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(ivtIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("MulVecT/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(vtIn, nil)
		}
	})
	b.Run("MulVecT/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(vtIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("Row/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Row(1)
		}
	})
	b.Run("Row/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Row(1).(vec.Vector3D)[0]
		}
	})
	b.Run("Col/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Col(1, nil)
		}
	})
	b.Run("Col/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Col(1, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("Diagonal/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Diagonal(nil)
		}
	})
	b.Run("Diagonal/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Diagonal(nil).(vec.Vector3D)[0]
		}
	})
	b.Run("Det/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Det()
		}
	})
	b.Run("Inverse/ptr", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			var d Matrix3x3
			if m.Inverse(&d) == nil {
				invAccF += d[0][0]
			}
		}
	})
	b.Run("Rank/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccI += m.Rank()
		}
	})
	b.Run("Flat/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Flat()[0]
		}
	})
}

func BenchmarkInventory4x4(b *testing.B) {
	m := invFill4x4(1)
	o := invFill4x4(2)
	mulL, mulR := invFill4x4(2), invFill4x4(3)
	var io matTypes.Matrix = o
	var iL, iR matTypes.Matrix = mulL, mulR

	vIn, vtIn := vec.Vector4D{1, 2, 3, 4}, vec.Vector4D{1, 2, 3, 4}
	var ivIn, ivtIn vecTypes.Vector = vIn, vtIn

	_, _, _, _, _ = io, iL, iR, ivIn, ivtIn
	b.Run("Add/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(io)
		}
	})
	b.Run("Add/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(io).(Matrix4x4)[0][0]
		}
	})
	b.Run("Add/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(o)
		}
	})
	b.Run("Add/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(o).(Matrix4x4)[0][0]
		}
	})
	b.Run("Add/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(&o)
		}
	})
	b.Run("Add/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(&o).(Matrix4x4)[0][0]
		}
	})
	b.Run("Sub/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(io)
		}
	})
	b.Run("Sub/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(io).(Matrix4x4)[0][0]
		}
	})
	b.Run("Sub/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(o)
		}
	})
	b.Run("Sub/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(o).(Matrix4x4)[0][0]
		}
	})
	b.Run("Sub/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(&o)
		}
	})
	b.Run("Sub/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(&o).(Matrix4x4)[0][0]
		}
	})
	b.Run("Transpose/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(io)
		}
	})
	b.Run("Transpose/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(io).(Matrix4x4)[0][0]
		}
	})
	b.Run("Transpose/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(o)
		}
	})
	b.Run("Transpose/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(o).(Matrix4x4)[0][0]
		}
	})
	b.Run("Transpose/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(&o)
		}
	})
	b.Run("Transpose/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(&o).(Matrix4x4)[0][0]
		}
	})
	b.Run("Mul/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(iL, iR)
		}
	})
	b.Run("Mul/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(iL, iR).(Matrix4x4)[0][0]
		}
	})
	b.Run("Mul/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(mulL, mulR)
		}
	})
	b.Run("Mul/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(mulL, mulR).(Matrix4x4)[0][0]
		}
	})
	b.Run("Mul/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(&mulL, &mulR)
		}
	})
	b.Run("Mul/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(&mulL, &mulR).(Matrix4x4)[0][0]
		}
	})
	ivDiag := vecTypes.Vector(vec.Vector4D{1, 2, 3, 4})
	b.Run("MulDiag/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(io, ivDiag)
		}
	})
	b.Run("MulDiag/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(io, ivDiag).(Matrix4x4)[0][0]
		}
	})
	b.Run("MulDiag/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(o, ivDiag)
		}
	})
	b.Run("MulDiag/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(o, ivDiag).(Matrix4x4)[0][0]
		}
	})
	b.Run("MulDiag/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(&o, ivDiag)
		}
	})
	b.Run("MulDiag/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(&o, ivDiag).(Matrix4x4)[0][0]
		}
	})
	b.Run("MulC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulC(2)
		}
	})
	b.Run("MulC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulC(2).(Matrix4x4)[0][0]
		}
	})
	b.Run("DivC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.DivC(2)
		}
	})
	b.Run("DivC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.DivC(2).(Matrix4x4)[0][0]
		}
	})
	b.Run("Clone/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Clone()
		}
	})
	b.Run("Clone/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Clone().(Matrix4x4)[0][0]
		}
	})
	b.Run("Eye/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Eye()
		}
	})
	b.Run("Eye/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Eye().(Matrix4x4)[0][0]
		}
	})
	b.Run("MulVec/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(ivIn, nil)
		}
	})
	b.Run("MulVec/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(ivIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("MulVec/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(vIn, nil)
		}
	})
	b.Run("MulVec/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(vIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("MulVecT/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(ivtIn, nil)
		}
	})
	b.Run("MulVecT/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(ivtIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("MulVecT/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(vtIn, nil)
		}
	})
	b.Run("MulVecT/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(vtIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("Row/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Row(1)
		}
	})
	b.Run("Row/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Row(1).(vec.Vector4D)[0]
		}
	})
	b.Run("Col/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Col(1, nil)
		}
	})
	b.Run("Col/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Col(1, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("Diagonal/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Diagonal(nil)
		}
	})
	b.Run("Diagonal/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Diagonal(nil).(vec.Vector4D)[0]
		}
	})
	b.Run("Det/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Det()
		}
	})
	b.Run("Inverse/ptr", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			var d Matrix4x4
			if m.Inverse(&d) == nil {
				invAccF += d[0][0]
			}
		}
	})
	b.Run("Rank/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccI += m.Rank()
		}
	})
	b.Run("Flat/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Flat()[0]
		}
	})
}

func BenchmarkInventory3x4(b *testing.B) {
	m := invFill3x4(1)
	o := invFill3x4(2)
	mulL, mulR := invFill3x4(2), invFill4x4(3)
	var io matTypes.Matrix = o
	var iL, iR matTypes.Matrix = mulL, mulR

	vIn, vtIn := vec.Vector4D{1, 2, 3, 4}, vec.Vector3D{1, 2, 3}
	var ivIn, ivtIn vecTypes.Vector = vIn, vtIn

	_, _, _, _, _ = io, iL, iR, ivIn, ivtIn
	b.Run("Add/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(io)
		}
	})
	b.Run("Add/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(io).(Matrix3x4)[0][0]
		}
	})
	b.Run("Add/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(o)
		}
	})
	b.Run("Add/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(o).(Matrix3x4)[0][0]
		}
	})
	b.Run("Add/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(&o)
		}
	})
	b.Run("Add/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(&o).(Matrix3x4)[0][0]
		}
	})
	b.Run("Sub/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(io)
		}
	})
	b.Run("Sub/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(io).(Matrix3x4)[0][0]
		}
	})
	b.Run("Sub/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(o)
		}
	})
	b.Run("Sub/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(o).(Matrix3x4)[0][0]
		}
	})
	b.Run("Sub/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(&o)
		}
	})
	b.Run("Sub/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(&o).(Matrix3x4)[0][0]
		}
	})
	b.Run("Transpose/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(io)
		}
	})
	b.Run("Transpose/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(io).(Matrix4x3)[0][0]
		}
	})
	b.Run("Transpose/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(o)
		}
	})
	b.Run("Transpose/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(o).(Matrix4x3)[0][0]
		}
	})
	b.Run("Transpose/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(&o)
		}
	})
	b.Run("Transpose/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(&o).(Matrix4x3)[0][0]
		}
	})
	b.Run("Mul/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(iL, iR)
		}
	})
	b.Run("Mul/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(iL, iR).(Matrix3x4)[0][0]
		}
	})
	b.Run("Mul/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(mulL, mulR)
		}
	})
	b.Run("Mul/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(mulL, mulR).(Matrix3x4)[0][0]
		}
	})
	b.Run("Mul/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(&mulL, &mulR)
		}
	})
	b.Run("Mul/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(&mulL, &mulR).(Matrix3x4)[0][0]
		}
	})
	ivDiag := vecTypes.Vector(vec.Vector4D{1, 2, 3, 4})
	b.Run("MulDiag/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(io, ivDiag)
		}
	})
	b.Run("MulDiag/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(io, ivDiag).(Matrix3x4)[0][0]
		}
	})
	b.Run("MulDiag/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(o, ivDiag)
		}
	})
	b.Run("MulDiag/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(o, ivDiag).(Matrix3x4)[0][0]
		}
	})
	b.Run("MulDiag/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(&o, ivDiag)
		}
	})
	b.Run("MulDiag/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(&o, ivDiag).(Matrix3x4)[0][0]
		}
	})
	b.Run("MulC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulC(2)
		}
	})
	b.Run("MulC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulC(2).(Matrix3x4)[0][0]
		}
	})
	b.Run("DivC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.DivC(2)
		}
	})
	b.Run("DivC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.DivC(2).(Matrix3x4)[0][0]
		}
	})
	b.Run("Clone/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Clone()
		}
	})
	b.Run("Clone/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Clone().(Matrix3x4)[0][0]
		}
	})
	b.Run("Eye/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Eye()
		}
	})
	b.Run("Eye/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Eye().(Matrix3x4)[0][0]
		}
	})
	b.Run("MulVec/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(ivIn, nil)
		}
	})
	b.Run("MulVec/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(ivIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("MulVec/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(vIn, nil)
		}
	})
	b.Run("MulVec/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(vIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("MulVecT/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(ivtIn, nil)
		}
	})
	b.Run("MulVecT/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(ivtIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("MulVecT/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(vtIn, nil)
		}
	})
	b.Run("MulVecT/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(vtIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("Row/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Row(1)
		}
	})
	b.Run("Row/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Row(1).(vec.Vector4D)[0]
		}
	})
	b.Run("Col/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Col(1, nil)
		}
	})
	b.Run("Col/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Col(1, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("Diagonal/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Diagonal(nil)
		}
	})
	b.Run("Diagonal/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Diagonal(nil).(vec.Vector3D)[0]
		}
	})
	b.Run("Rank/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccI += m.Rank()
		}
	})
	b.Run("Flat/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Flat()[0]
		}
	})
}

func BenchmarkInventory4x3(b *testing.B) {
	m := invFill4x3(1)
	o := invFill4x3(2)
	mulL, mulR := invFill4x3(2), invFill3x3(3)
	var io matTypes.Matrix = o
	var iL, iR matTypes.Matrix = mulL, mulR

	vIn, vtIn := vec.Vector3D{1, 2, 3}, vec.Vector4D{1, 2, 3, 4}
	var ivIn, ivtIn vecTypes.Vector = vIn, vtIn

	_, _, _, _, _ = io, iL, iR, ivIn, ivtIn
	b.Run("Add/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(io)
		}
	})
	b.Run("Add/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(io).(Matrix4x3)[0][0]
		}
	})
	b.Run("Add/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(o)
		}
	})
	b.Run("Add/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(o).(Matrix4x3)[0][0]
		}
	})
	b.Run("Add/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Add(&o)
		}
	})
	b.Run("Add/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Add(&o).(Matrix4x3)[0][0]
		}
	})
	b.Run("Sub/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(io)
		}
	})
	b.Run("Sub/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(io).(Matrix4x3)[0][0]
		}
	})
	b.Run("Sub/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(o)
		}
	})
	b.Run("Sub/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(o).(Matrix4x3)[0][0]
		}
	})
	b.Run("Sub/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Sub(&o)
		}
	})
	b.Run("Sub/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Sub(&o).(Matrix4x3)[0][0]
		}
	})
	b.Run("Transpose/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(io)
		}
	})
	b.Run("Transpose/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(io).(Matrix3x4)[0][0]
		}
	})
	b.Run("Transpose/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(o)
		}
	})
	b.Run("Transpose/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(o).(Matrix3x4)[0][0]
		}
	})
	b.Run("Transpose/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Transpose(&o)
		}
	})
	b.Run("Transpose/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Transpose(&o).(Matrix3x4)[0][0]
		}
	})
	b.Run("Mul/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(iL, iR)
		}
	})
	b.Run("Mul/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(iL, iR).(Matrix4x3)[0][0]
		}
	})
	b.Run("Mul/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(mulL, mulR)
		}
	})
	b.Run("Mul/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(mulL, mulR).(Matrix4x3)[0][0]
		}
	})
	b.Run("Mul/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Mul(&mulL, &mulR)
		}
	})
	b.Run("Mul/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Mul(&mulL, &mulR).(Matrix4x3)[0][0]
		}
	})
	ivDiag := vecTypes.Vector(vec.Vector3D{1, 2, 3})
	b.Run("MulDiag/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(io, ivDiag)
		}
	})
	b.Run("MulDiag/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(io, ivDiag).(Matrix4x3)[0][0]
		}
	})
	b.Run("MulDiag/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(o, ivDiag)
		}
	})
	b.Run("MulDiag/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(o, ivDiag).(Matrix4x3)[0][0]
		}
	})
	b.Run("MulDiag/ptr/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulDiag(&o, ivDiag)
		}
	})
	b.Run("MulDiag/ptr/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulDiag(&o, ivDiag).(Matrix4x3)[0][0]
		}
	})
	b.Run("MulC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.MulC(2)
		}
	})
	b.Run("MulC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulC(2).(Matrix4x3)[0][0]
		}
	})
	b.Run("DivC/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.DivC(2)
		}
	})
	b.Run("DivC/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.DivC(2).(Matrix4x3)[0][0]
		}
	})
	b.Run("Clone/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Clone()
		}
	})
	b.Run("Clone/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Clone().(Matrix4x3)[0][0]
		}
	})
	b.Run("Eye/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invMatSink = m.Eye()
		}
	})
	b.Run("Eye/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Eye().(Matrix4x3)[0][0]
		}
	})
	b.Run("MulVec/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(ivIn, nil)
		}
	})
	b.Run("MulVec/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(ivIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("MulVec/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVec(vIn, nil)
		}
	})
	b.Run("MulVec/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVec(vIn, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("MulVecT/iface/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(ivtIn, nil)
		}
	})
	b.Run("MulVecT/iface/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(ivtIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("MulVecT/value/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.MulVecT(vtIn, nil)
		}
	})
	b.Run("MulVecT/value/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.MulVecT(vtIn, nil).(vec.Vector3D)[0]
		}
	})
	b.Run("Row/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Row(1)
		}
	})
	b.Run("Row/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Row(1).(vec.Vector3D)[0]
		}
	})
	b.Run("Col/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Col(1, nil)
		}
	})
	b.Run("Col/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Col(1, nil).(vec.Vector4D)[0]
		}
	})
	b.Run("Diagonal/sink", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invVecSink = m.Diagonal(nil)
		}
	})
	b.Run("Diagonal/local", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Diagonal(nil).(vec.Vector3D)[0]
		}
	})
	b.Run("Rank/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccI += m.Rank()
		}
	})
	b.Run("Flat/value", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			invAccF += m.Flat()[0]
		}
	})
}
