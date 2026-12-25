package eager

import (
	"fmt"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/types/shape"
)

// panicText is what f panics with, as text; it fails the test if f does not panic.
func panicText(t *testing.T, f func()) string {
	t.Helper()
	var text string
	func() {
		defer func() {
			r := recover()
			if r == nil {
				t.Fatal("did not panic")
			}
			text = fmt.Sprint(r)
		}()
		f()
	}()
	return text
}

// A panic text begins with the name of the method that panicked, so that the caller finds the call that was wrong.
func TestPanicTextsNameTheMethodThatPanicked(t *testing.T) {
	m := FromFloat32(shape.NewShape(2, 2), []float32{1, 2, 3, 4})
	other := FromFloat32(shape.NewShape(3), []float32{1, 2, 3})
	for _, c := range []struct {
		name string
		call func()
		want string
	}{
		{"FillFunc shape", func() { m.FillFunc(other, func() float64 { return 1 }) }, "tensor.FillFunc: destination shape mismatch"},
		{"ArgMax dim", func() { m.ArgMax(nil, 5) }, "tensor.ArgMax: dimension 5 out of range"},
		{"ArgMin dim", func() { m.ArgMin(nil, 5) }, "tensor.ArgMin: dimension 5 out of range"},
		{"L2Normalize dim", func() { m.L2Normalize(nil, 2) }, "tensor.L2Normalize: dimension 2 out of range"},
	} {
		t.Run(c.name, func(t *testing.T) {
			if got := panicText(t, c.call); !strings.HasPrefix(got, c.want) {
				t.Errorf("panic text %q does not begin with %q", got, c.want)
			}
		})
	}
}
