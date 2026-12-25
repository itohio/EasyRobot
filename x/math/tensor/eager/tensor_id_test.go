package eager

import (
	"testing"
	"unsafe"

	"github.com/itohio/EasyRobot/x/types/shape"
)

// A tensor with data but no elements has no first element to name: ID is 0, as for the empty tensor.
func TestIDOfTensorWithoutElements(t *testing.T) {
	for name, tensor := range map[string]Tensor{
		"no shape and no data":        {},
		"zero-size float32":           FromFloat32(shape.NewShape(0), []float32{}),
		"zero rows":                   FromFloat32(shape.NewShape(0, 3), nil),
		"zero-size, spare capacity":   FromFloat32(shape.NewShape(0), make([]float32, 0, 4)),
		"zero-size int32":             FromArray(shape.NewShape(0), []int32{}),
		"zero-size float64 of 2 cols": FromArray(shape.NewShape(0, 2), []float64{}),
	} {
		t.Run(name, func(t *testing.T) {
			defer func() {
				if r := recover(); r != nil {
					t.Fatalf("ID panicked: %v", r)
				}
			}()
			if id := tensor.ID(); id != 0 {
				t.Fatalf("ID = %#x, want 0", id)
			}
		})
	}
}

// The ID of a tensor with elements is the address of its first one, for every element type that has one.
func TestIDIsTheAddressOfTheFirstElement(t *testing.T) {
	f32 := []float32{1, 2, 3}
	i16 := []int16{1, 2, 3}
	for name, c := range map[string]struct {
		tensor Tensor
		want   uintptr
	}{
		"float32": {FromFloat32(shape.NewShape(3), f32), uintptr(unsafe.Pointer(&f32[0]))},
		"int16":   {FromArray(shape.NewShape(3), i16), uintptr(unsafe.Pointer(&i16[0]))},
	} {
		if got := c.tensor.ID(); got != c.want || got == 0 {
			t.Errorf("%s: ID = %#x, want %#x", name, got, c.want)
		}
	}
}
