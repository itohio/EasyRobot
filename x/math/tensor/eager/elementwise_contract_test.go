package eager

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// The receiver-and-result contract of types.ElementWise, as the doc comments of its methods state it: nineteen methods work in place
// when dst is nil, thirteen (the comparisons and Where) return a new tensor; with a dst none changes the receiver.

func ewVals(t types.Tensor) []float32 { return t.Data().([]float32) }

func ewT(v ...float32) Tensor {
	return FromFloat32(shape.NewShape(len(v)), append([]float32(nil), v...))
}

// same reports whether a and b are views of one buffer (a tensor is a value, so identity is the buffer).
func ewSame(a, b types.Tensor) bool {
	if a == nil || b == nil {
		return false
	}
	x, y := ewVals(a), ewVals(b)
	return len(x) > 0 && len(y) > 0 && &x[0] == &y[0]
}

func ewNear(got, want []float32) bool {
	if len(got) != len(want) {
		return false
	}
	for i := range got {
		if d := math.Abs(float64(got[i] - want[i])); d > 1e-5*math.Max(1, math.Abs(float64(want[i]))) {
			return false
		}
	}
	return true
}

type ewCase struct {
	name  string
	in    []float32 // the receiver's elements
	other []float32 // the second operand of a binary method (nil for the others)
	call  func(t, dst, other types.Tensor) types.Tensor
	want  []float32
}

func ewInPlaceCases() []ewCase {
	bin := func(f func(t Tensor, dst, o types.Tensor) types.Tensor) func(t, dst, o types.Tensor) types.Tensor {
		return func(t, dst, o types.Tensor) types.Tensor { return f(t.(Tensor), dst, o) }
	}
	un := func(f func(t Tensor, dst types.Tensor) types.Tensor) func(t, dst, o types.Tensor) types.Tensor {
		return func(t, dst, o types.Tensor) types.Tensor { return f(t.(Tensor), dst) }
	}
	x := []float32{1, 2, 3, 4}
	o := []float32{10, 20, 30, 40}
	return []ewCase{
		{"Add", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.Add(d, o) }), []float32{11, 22, 33, 44}},
		{"Subtract", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.Subtract(d, o) }), []float32{-9, -18, -27, -36}},
		{"Multiply", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.Multiply(d, o) }), []float32{10, 40, 90, 160}},
		{"Divide", []float32{20, 40, 90, 160}, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.Divide(d, o) }), []float32{2, 2, 3, 4}},
		{"ScalarMul", x, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.ScalarMul(d, 3) }), []float32{3, 6, 9, 12}},
		{"AddScalar", x, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.AddScalar(d, 5) }), []float32{6, 7, 8, 9}},
		{"SubScalar", x, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.SubScalar(d, 1) }), []float32{0, 1, 2, 3}},
		{"MulScalar", x, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.MulScalar(d, 3) }), []float32{3, 6, 9, 12}},
		{"DivScalar", []float32{2, 4, 6, 8}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.DivScalar(d, 2) }), []float32{1, 2, 3, 4}},
		{"Square", x, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Square(d) }), []float32{1, 4, 9, 16}},
		{"Sqrt", []float32{4, 9, 16, 25}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Sqrt(d) }), []float32{2, 3, 4, 5}},
		{"Exp", []float32{0, 1, 2, 3}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Exp(d) }), []float32{1, float32(math.E), float32(math.Exp(2)), float32(math.Exp(3))}},
		{"Log", []float32{1, 2, 4, 8}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Log(d) }), []float32{0, float32(math.Ln2), float32(2 * math.Ln2), float32(3 * math.Ln2)}},
		{"Pow", x, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Pow(d, 2) }), []float32{1, 4, 9, 16}},
		{"Abs", []float32{-1, 2, -3, 4}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Abs(d) }), []float32{1, 2, 3, 4}},
		{"Sign", []float32{-2, 0, 3, -4}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Sign(d) }), []float32{-1, 0, 1, -1}},
		{"Cos", []float32{0, 1, 2, 3}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Cos(d) }), []float32{1, float32(math.Cos(1)), float32(math.Cos(2)), float32(math.Cos(3))}},
		{"Sin", []float32{0, 1, 2, 3}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Sin(d) }), []float32{0, float32(math.Sin(1)), float32(math.Sin(2)), float32(math.Sin(3))}},
		{"Negative", []float32{1, -2, 3, -4}, nil, un(func(t Tensor, d types.Tensor) types.Tensor { return t.Negative(d) }), []float32{-1, 2, -3, 4}},
	}
}

func ewNewTensorCases() []ewCase {
	bin := func(f func(t Tensor, dst, o types.Tensor) types.Tensor) func(t, dst, o types.Tensor) types.Tensor {
		return func(t, dst, o types.Tensor) types.Tensor { return f(t.(Tensor), dst, o) }
	}
	sc := func(f func(t Tensor, dst types.Tensor) types.Tensor) func(t, dst, o types.Tensor) types.Tensor {
		return func(t, dst, o types.Tensor) types.Tensor { return f(t.(Tensor), dst) }
	}
	x := []float32{1, 5, 3, 7}
	o := []float32{2, 5, 1, 7}
	return []ewCase{
		{"Equal", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.Equal(d, o) }), []float32{0, 1, 0, 1}},
		{"Greater", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.Greater(d, o) }), []float32{0, 0, 1, 0}},
		{"Less", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.Less(d, o) }), []float32{1, 0, 0, 0}},
		{"NotEqual", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.NotEqual(d, o) }), []float32{1, 0, 1, 0}},
		{"GreaterEqual", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.GreaterEqual(d, o) }), []float32{0, 1, 1, 1}},
		{"LessEqual", x, o, bin(func(t Tensor, d, o types.Tensor) types.Tensor { return t.LessEqual(d, o) }), []float32{1, 1, 0, 1}},
		{"EqualScalar", x, nil, sc(func(t Tensor, d types.Tensor) types.Tensor { return t.EqualScalar(d, 5) }), []float32{0, 1, 0, 0}},
		{"NotEqualScalar", x, nil, sc(func(t Tensor, d types.Tensor) types.Tensor { return t.NotEqualScalar(d, 5) }), []float32{1, 0, 1, 1}},
		{"GreaterScalar", x, nil, sc(func(t Tensor, d types.Tensor) types.Tensor { return t.GreaterScalar(d, 3) }), []float32{0, 1, 0, 1}},
		{"LessScalar", x, nil, sc(func(t Tensor, d types.Tensor) types.Tensor { return t.LessScalar(d, 3) }), []float32{1, 0, 0, 0}},
		{"GreaterEqualScalar", x, nil, sc(func(t Tensor, d types.Tensor) types.Tensor { return t.GreaterEqualScalar(d, 3) }), []float32{0, 1, 1, 1}},
		{"LessEqualScalar", x, nil, sc(func(t Tensor, d types.Tensor) types.Tensor { return t.LessEqualScalar(d, 3) }), []float32{1, 0, 1, 0}},
	}
}

const ewSentinel = -77

func ewFilled(n int) Tensor {
	v := make([]float32, n)
	for i := range v {
		v[i] = ewSentinel
	}
	return ewT(v...)
}

func ewUntouched(t types.Tensor, n int) bool {
	for _, x := range ewVals(t) {
		if x != ewSentinel {
			return false
		}
	}
	return len(ewVals(t)) == n
}

func TestInPlaceFamilyModifiesTheReceiverWithANilDstAndNotWithADst(t *testing.T) {
	for _, c := range ewInPlaceCases() {
		var other types.Tensor
		if c.other != nil {
			other = ewT(c.other...)
		}
		// nil dst: the receiver holds the result and is what comes back.
		recv := ewT(c.in...)
		r := c.call(recv, nil, other)
		if !ewSame(r, recv) || !ewNear(ewVals(recv), c.want) {
			t.Errorf("%s(nil, ...): receiver = %v, returned the receiver %v, want the receiver to hold %v", c.name, ewVals(recv), ewSame(r, recv), c.want)
		}
		// dst: dst holds the result and is what comes back; the receiver is as it was.
		recv, dst := ewT(c.in...), ewFilled(len(c.in))
		r = c.call(recv, dst, other)
		if !ewSame(r, dst) || ewSame(r, recv) || !ewNear(ewVals(dst), c.want) || !ewNear(ewVals(recv), c.in) {
			t.Errorf("%s(dst, ...): returned dst %v, dst = %v, receiver = %v; want dst = %v and the receiver unchanged %v", c.name, ewSame(r, dst), ewVals(dst), ewVals(recv), c.want, c.in)
		}
		// dst may be the receiver itself.
		recv = ewT(c.in...)
		if r = c.call(recv, recv, other); !ewSame(r, recv) || !ewNear(ewVals(recv), c.want) {
			t.Errorf("%s(receiver, ...): receiver = %v, want %v", c.name, ewVals(recv), c.want)
		}
		// An empty receiver is returned as it is and dst is not written.
		dst = ewFilled(len(c.in))
		if r = c.call(Tensor{}, dst, other); r == nil || r.Shape() != nil || !ewUntouched(dst, len(c.in)) {
			t.Errorf("%s on an empty receiver: returned %v, dst = %v; want the empty receiver and an untouched dst", c.name, r, ewVals(dst))
		}
		// A dst of another shape panics.
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s with a dst of another shape did not panic", c.name)
				}
			}()
			c.call(ewT(c.in...), ewT(1, 2), other)
		}()
	}
}

func TestBinaryInPlaceMethodsReturnTheReceiverUntouchedForANilOperand(t *testing.T) {
	for _, c := range ewInPlaceCases() {
		if c.other == nil {
			continue
		}
		recv, dst := ewT(c.in...), ewFilled(len(c.in))
		if r := c.call(recv, dst, nil); !ewSame(r, recv) || !ewNear(ewVals(recv), c.in) || !ewUntouched(dst, len(c.in)) {
			t.Errorf("%s(dst, nil): returned the receiver %v, receiver = %v, dst = %v; want the receiver, unchanged, and an untouched dst", c.name, ewSame(r, recv), ewVals(recv), ewVals(dst))
		}
	}
}

func TestNewTensorFamilyNeverModifiesTheReceiver(t *testing.T) {
	for _, c := range ewNewTensorCases() {
		var other types.Tensor
		if c.other != nil {
			other = ewT(c.other...)
		}
		// nil dst: a new tensor of the receiver's type and shape.
		recv := ewT(c.in...)
		r := c.call(recv, nil, other)
		if r == nil || ewSame(r, recv) || !ewNear(ewVals(recv), c.in) || !ewNear(ewVals(r), c.want) || r.DataType() != recv.DataType() || !r.Shape().Equal(recv.Shape()) {
			t.Errorf("%s(nil, ...): got %v (receiver %v), want a new tensor holding %v and the receiver unchanged", c.name, r, ewVals(recv), c.want)
		}
		// dst: the result goes to dst, which is what comes back.
		recv, dst := ewT(c.in...), ewFilled(len(c.in))
		r = c.call(recv, dst, other)
		if !ewSame(r, dst) || ewSame(r, recv) || !ewNear(ewVals(dst), c.want) || !ewNear(ewVals(recv), c.in) {
			t.Errorf("%s(dst, ...): returned dst %v, dst = %v, receiver = %v; want dst = %v and the receiver unchanged", c.name, ewSame(r, dst), ewVals(dst), ewVals(recv), c.want)
		}
		// An empty receiver, or (binary) a nil operand, gives a nil Tensor and writes nothing.
		dst = ewFilled(len(c.in))
		if r = c.call(Tensor{}, dst, other); r != nil || !ewUntouched(dst, len(c.in)) {
			t.Errorf("%s on an empty receiver: returned %v, dst = %v; want nil and an untouched dst", c.name, r, ewVals(dst))
		}
		if other != nil {
			if r = c.call(ewT(c.in...), dst, nil); r != nil || !ewUntouched(dst, len(c.in)) {
				t.Errorf("%s(dst, nil): returned %v, dst = %v; want nil and an untouched dst", c.name, r, ewVals(dst))
			}
		}
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%s with a dst of another shape did not panic", c.name)
				}
			}()
			c.call(ewT(c.in...), ewT(1, 2), other)
		}()
	}
}

func TestWhereReturnsANewTensorAndNeverModifiesItsArguments(t *testing.T) {
	tmpl, cond, a, b := ewT(9, 9, 9, 9), ewT(1, 0, 2, -1), ewT(10, 20, 30, 40), ewT(-1, -2, -3, -4)
	want := []float32{10, -2, 30, -4} // a where condition > 0, else b
	r := tmpl.Where(nil, cond, a, b)
	if r == nil || ewSame(r, tmpl) || ewSame(r, a) || ewSame(r, b) || !ewNear(ewVals(r), want) {
		t.Fatalf("Where(nil, ...) = %v, want a new tensor holding %v", r, want)
	}
	if !ewNear(ewVals(tmpl), []float32{9, 9, 9, 9}) || !ewNear(ewVals(cond), []float32{1, 0, 2, -1}) || !ewNear(ewVals(a), []float32{10, 20, 30, 40}) || !ewNear(ewVals(b), []float32{-1, -2, -3, -4}) {
		t.Errorf("Where changed an argument: %v %v %v %v", ewVals(tmpl), ewVals(cond), ewVals(a), ewVals(b))
	}
	dst := ewFilled(4)
	if r = tmpl.Where(dst, cond, a, b); !ewSame(r, dst) || !ewNear(ewVals(dst), want) || !ewNear(ewVals(tmpl), []float32{9, 9, 9, 9}) {
		t.Errorf("Where(dst, ...) returned dst %v, dst = %v; want dst = %v and the template unchanged", ewSame(r, dst), ewVals(dst), want)
	}
	dst = ewFilled(4)
	if r = tmpl.Where(dst, nil, a, b); r != nil || !ewUntouched(dst, 4) {
		t.Errorf("Where(dst, nil condition, ...) = %v, dst = %v; want nil and an untouched dst", r, ewVals(dst))
	}
	if r = (Tensor{}).Where(dst, cond, a, b); r != nil || !ewUntouched(dst, 4) {
		t.Errorf("Where on an empty receiver = %v; want nil and an untouched dst", r)
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("Where with a dst of another shape did not panic")
			}
		}()
		tmpl.Where(ewT(1, 2), cond, a, b)
	}()
}

// The doc comments' special cases: none of these panics, and they are what the methods do.
func TestElementWiseSpecialValuesAndDataTypes(t *testing.T) {
	// Divide skips a zero divisor: the destination keeps its value (the receiver's when in place, dst's with a dst).
	recv := ewT(1, 2, 3)
	recv.Divide(nil, ewT(0, 2, 0))
	if !ewNear(ewVals(recv), []float32{1, 1, 3}) {
		t.Errorf("Divide in place by [0 2 0] = %v, want [1 1 3]", ewVals(recv))
	}
	dst := ewT(-7, -7, -7)
	ewT(1, 2, 3).Divide(dst, ewT(0, 2, 0))
	if !ewNear(ewVals(dst), []float32{-7, 1, -7}) {
		t.Errorf("Divide into dst by [0 2 0] = %v, want [-7 1 -7]", ewVals(dst))
	}
	// DivScalar by zero writes nothing.
	recv, dst = ewT(1, 2), ewT(-7, -7)
	recv.DivScalar(nil, 0)
	ewT(1, 2).DivScalar(dst, 0)
	if !ewNear(ewVals(recv), []float32{1, 2}) || !ewNear(ewVals(dst), []float32{-7, -7}) {
		t.Errorf("DivScalar by 0: receiver %v, dst %v; want both untouched", ewVals(recv), ewVals(dst))
	}
	inf := float32(math.Inf(1))
	for _, c := range []struct {
		name string
		got  types.Tensor
		want []float32
	}{
		{"Sqrt of a negative is 0", ewT(-4, 4).Sqrt(nil), []float32{0, 2}},
		{"Log of 0 and of a negative is -Inf", ewT(0, -1).Log(nil), []float32{-inf, -inf}},
		{"Exp saturates", ewT(100, -100).Exp(nil), []float32{inf, 0}},
		{"Pow: 0 to a negative power is +Inf", ewT(0).Pow(nil, -1), []float32{inf}},
	} {
		if !ewNear(ewVals(c.got), c.want) {
			t.Errorf("%s: got %v, want %v", c.name, ewVals(c.got), c.want)
		}
	}
	if r := ewT(-8).Pow(nil, 0.5); !math.IsNaN(float64(ewVals(r)[0])) {
		t.Errorf("Pow of a negative base to a fractional power = %v, want NaN", ewVals(r))
	}
	// A comparison result has the receiver's data type, not a boolean one; Sign and Negative take integers, Add does not.
	i32 := New(types.INT32, shape.NewShape(2))
	if r := i32.Greater(nil, New(types.INT32, shape.NewShape(2))); r.DataType() != types.INT32 {
		t.Errorf("Greater on int32 returned %v, want int32", r.DataType())
	}
	if r := i32.Sign(nil); r.DataType() != types.INT32 {
		t.Errorf("Sign on int32 returned %v", r.DataType())
	}
	func() {
		defer func() {
			if recover() == nil {
				t.Error("Add on int32 did not panic")
			}
		}()
		i32.Add(nil, New(types.INT32, shape.NewShape(2)))
	}()
}
