package vec

import (
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
	"testing"

	"github.com/stretchr/testify/assert"
)

// Hamilton product (1,2,3,4)*(5,6,7,8) in x,y,z,w order, by hand:
//
//	x = w1x2 + x1w2 + y1z2 - z1y2 = 20 + 8 + 14 - 18 = 24
//	y = w1y2 - x1z2 + y1w2 + z1x2 = 24 - 7 + 16 + 15 = 48
//	z = w1z2 + x1y2 - y1x2 + z1w2 = 28 + 6 - 10 + 24 = 48
//	w = w1w2 - x1x2 - y1y2 - z1z2 = 32 - 5 - 12 - 21 = -6
var hamilton = [4]float32{24, 48, 48, -6}

// Product takes a vecTypes.Quaternion, which is just a Vector: the operand may be
// any 4-element Vector, and it is read through XYZW, not asserted to a type.
func TestProduct_OperandOfEitherConcreteType(t *testing.T) {
	cases := map[string]func() any{
		"Quaternion.Product(Quaternion)": func() any { return Quaternion{1, 2, 3, 4}.Product(Quaternion{5, 6, 7, 8}) },
		"Quaternion.Product(Vector)":     func() any { return Quaternion{1, 2, 3, 4}.Product(Vector{5, 6, 7, 8}) },
		"Vector.Product(Quaternion)":     func() any { return Vector{1, 2, 3, 4}.Product(Quaternion{5, 6, 7, 8}) },
		"Vector.Product(Vector)":         func() any { return Vector{1, 2, 3, 4}.Product(Vector{5, 6, 7, 8}) },
	}
	for name, call := range cases {
		t.Run(name, func(t *testing.T) {
			var got any
			if !assert.NotPanics(t, func() { got = call() }) {
				return
			}
			v := got.(interface {
				XYZW() (float32, float32, float32, float32)
			})
			x, y, z, w := v.XYZW()
			assert.Equal(t, hamilton, [4]float32{x, y, z, w})
		})
	}
}

func TestProduct_ResultTypeFollowsReceiver(t *testing.T) {
	_, isQ := Quaternion{1, 2, 3, 4}.Product(Vector{5, 6, 7, 8}).(Quaternion)
	assert.True(t, isQ, "Quaternion.Product returns a Quaternion")
	_, isV := Vector{1, 2, 3, 4}.Product(Quaternion{5, 6, 7, 8}).(Vector)
	assert.True(t, isV, "Vector.Product returns a Vector")
}

// Product has always written the result into the receiver's storage; an operand
// that is the receiver itself must still read as the pre-product value.
func TestProduct_OperandAliasesReceiver(t *testing.T) {
	q := Quaternion{1, 2, 3, 4}
	got := q.Product(q)
	// (1,2,3,4)^2: x=2*w*x=8, y=2*w*y=16, z=2*w*z=24, w=w*w-x*x-y*y-z*z=16-14=2
	assert.Equal(t, Quaternion{8, 16, 24, 2}, got)
}

func TestProduct_NoExtraAllocationForInterfaceOperand(t *testing.T) {
	a, b := Quaternion{1, 2, 3, 4}, Quaternion{5, 6, 7, 8}
	var op vecTypes.Quaternion = b
	n := testing.AllocsPerRun(100, func() { _ = a.Product(op) })
	t.Logf("Quaternion.Product(interface operand) allocs/op = %v", n)
	assert.LessOrEqual(t, n, 1.0)
}

func BenchmarkQuaternionProduct(b *testing.B) {
	c := Quaternion{0.1, 0.2, 0.3, 0.9}
	b.Run("concrete_operand", func(b *testing.B) {
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			a := Quaternion{1, 2, 3, 4}
			_ = a.Product(c)
		}
	})
	b.Run("interface_operand", func(b *testing.B) {
		var op vecTypes.Quaternion = c
		b.ReportAllocs()
		for i := 0; i < b.N; i++ {
			a := Quaternion{1, 2, 3, 4}
			_ = a.Product(op)
		}
	})
}
