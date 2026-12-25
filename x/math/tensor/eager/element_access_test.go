package eager

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// atSet runs f and reports a panic as text (empty when it did not panic).
func atSet(f func()) (panicked string) {
	defer func() {
		if r := recover(); r != nil {
			panicked = fmt.Sprint(r)
		}
	}()
	f()
	return ""
}

// Every data type that has a Go slice type (so New can make it) can be read with At and written with SetAt, by
// multi-dimensional index and by linear index. INT48 is stored in an int8.
func TestAtAndSetAtOnEveryDataType(t *testing.T) {
	for _, c := range []struct {
		name string
		dt   types.DataType
	}{
		{"INT64", types.INT64}, {"C64", types.C64}, {"FP64", types.FP64}, {"INT32", types.INT32}, {"FP32", types.FP32},
		{"INT", types.INT}, {"INT16", types.INT16}, {"INT8", types.INT8}, {"INT48", types.INT48}, {"UINT8", types.UINT8},
	} {
		x := New(c.dt, shape.NewShape(2, 2))
		if p := atSet(func() { x.SetAt(3, 1, 1); x.SetAt(2, 0, 1); x.SetAt(5, 2) }); p != "" {
			t.Errorf("%s SetAt panicked: %s", c.name, p)
			continue
		}
		var got [4]float64
		if p := atSet(func() { got = [4]float64{x.At(0, 0), x.At(0, 1), x.At(2), x.At(1, 1)} }); p != "" {
			t.Errorf("%s At panicked: %s", c.name, p)
			continue
		}
		if got != [4]float64{0, 2, 5, 3} {
			t.Errorf("%s: read back %v, want [0 2 5 3]", c.name, got)
		}
	}
}

// A value is stored as the element type holds it: a fraction is cut toward zero, a value beyond the type's range is
// clamped to it (as for the FP32, INT16 and INT8 tensors that already worked).
func TestSetAtConvertsAndClamps(t *testing.T) {
	for _, c := range []struct {
		name string
		dt   types.DataType
		set  float64
		want float64
	}{
		{"INT32 fraction", types.INT32, 2.9, 2},
		{"INT32 negative fraction", types.INT32, -2.9, -2},
		{"INT32 above range", types.INT32, 1e12, math.MaxInt32},
		{"INT32 below range", types.INT32, -1e12, math.MinInt32},
		{"INT64 fraction", types.INT64, -7.5, -7},
		{"INT64 above range", types.INT64, 1e30, math.MaxInt64},
		{"INT64 below range", types.INT64, -1e30, math.MinInt64},
		{"INT fraction", types.INT, 7.5, 7},
		{"INT above range", types.INT, 1e30, float64(math.MaxInt)},
		{"UINT8 fraction", types.UINT8, 7.9, 7},
		{"UINT8 above range", types.UINT8, 300, 255},
		{"UINT8 below range", types.UINT8, -4, 0},
		{"INT48 above range", types.INT48, 200, 127},
		{"C64 real", types.C64, 2.5, 2.5},
	} {
		x := New(c.dt, shape.NewShape(1))
		var got float64
		if p := atSet(func() { x.SetAt(c.set, 0); got = x.At(0) }); p != "" {
			t.Errorf("%s: panicked: %s", c.name, p)
			continue
		}
		if got != c.want {
			t.Errorf("%s: SetAt(%v) then At = %v, want %v", c.name, c.set, got, c.want)
		}
	}
}

// A complex64 element reads as its real part and is written with a zero imaginary part (the convention of x/types'
// casts).
func TestComplexElementsReadAsTheirRealPart(t *testing.T) {
	x := New(types.C64, shape.NewShape(2))
	x.Data().([]complex64)[1] = complex(3, 4)
	var got float64
	if p := atSet(func() { got = x.At(1) }); p != "" || got != 3 {
		t.Errorf("At on 3+4i = %v (panic %q), want 3", got, p)
	}
	if p := atSet(func() { x.SetAt(9, 1) }); p != "" || x.Data().([]complex64)[1] != complex(9, 0) {
		t.Errorf("SetAt(9) left %v (panic %q), want 9+0i", x.Data(), p)
	}
}

// An element type the tensor cannot read says which one in the panic text.
func TestAtOnAnUnsupportedElementTypeNamesIt(t *testing.T) {
	x := Tensor{shape: shape.NewShape(1), data: []uint16{7}}
	for name, f := range map[string]func(){"At": func() { x.At(0) }, "SetAt": func() { x.SetAt(1, 0) }} {
		if p := atSet(f); !strings.Contains(p, "unsupported data type []uint16") {
			t.Errorf("%s panic text %q does not name []uint16", name, p)
		}
	}
}
