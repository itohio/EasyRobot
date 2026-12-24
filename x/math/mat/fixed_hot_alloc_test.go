package mat

import (
	"testing"

	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
)

// A fixed-size matrix passed as the operand of Add, Sub, Transpose or Mul does not move to the heap because of it:
// the only allocation of a call is the boxing of the result into the interface it returns. The helpers that turn the
// operand into the concrete type once let it escape, through the text of the panic that refuses another type.
func TestFixedOperandsDoNotEscape(t *testing.T) {
	m4, o4, p4 := hot4x4(1), hot4x4(2), hot4x4(3)
	m34, o34 := hot3x4(1), hot3x4(2)
	m43, o43 := hot4x3(1), hot4x3(2)
	var m3, o3 Matrix3x3
	for _, c := range []struct {
		name string
		f    func() matTypes.Matrix
	}{
		{"Matrix4x4.Add", func() matTypes.Matrix { return m4.Add(o4) }},
		{"Matrix4x4.Sub", func() matTypes.Matrix { return m4.Sub(o4) }},
		{"Matrix4x4.Transpose", func() matTypes.Matrix { return m4.Transpose(o4) }},
		{"Matrix4x4.Mul", func() matTypes.Matrix { return m4.Mul(o4, p4) }},
		{"Matrix4x4.Add (pointer)", func() matTypes.Matrix { return m4.Add(&o4) }},
		{"Matrix3x4.Add", func() matTypes.Matrix { return m34.Add(o34) }},
		{"Matrix4x3.Add", func() matTypes.Matrix { return m43.Add(o43) }},
		{"Matrix3x3.Add", func() matTypes.Matrix { return m3.Add(o3) }},
	} {
		if n := testing.AllocsPerRun(100, func() { hotSink = c.f() }); n > 1 {
			t.Errorf("%s: %v allocations per call, want 1 (the result)", c.name, n)
		}
	}
}
