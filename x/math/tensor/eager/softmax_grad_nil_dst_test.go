package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// SoftmaxGrad with a nil destination creates a new tensor, as its doc says: neither the output (the receiver) nor the
// gradient is overwritten, and writing to the result does not change them.
func TestSoftmaxGradNilDstCreatesANewTensor(t *testing.T) {
	defer deadline(t)()
	for _, s := range []shape.Shape{shape.NewShape(5), shape.NewShape(3, 4), shape.NewShape(2, 3, 4)} {
		for dim := 0; dim < len(s); dim++ {
			y := FromArray(s, refSoftmax(softmaxInput(s.Size(), 1), s, dim))
			g := FromArray(s, softmaxInput(s.Size(), 2))
			wantY := append([]float32(nil), types.GetTensorData[[]float32](y)...)
			wantG := append([]float32(nil), types.GetTensorData[[]float32](g)...)

			got := y.SoftmaxGrad(nil, g, dim)

			if got == nil || !got.Shape().Equal(s) {
				t.Fatalf("%v dim %d: result %v, want a tensor of the shape", []int(s), dim, got)
			}
			for i, w := range wantY {
				if float32(y.At(unravel(s, i)...)) != w {
					t.Fatalf("%v dim %d: the output (receiver) was overwritten at %d", []int(s), dim, i)
				}
			}
			for i, w := range wantG {
				if float32(g.At(unravel(s, i)...)) != w {
					t.Fatalf("%v dim %d: the gradient was overwritten at %d", []int(s), dim, i)
				}
			}
			got.Fill(got, 123)
			if y.At(unravel(s, 0)...) == 123 || g.At(unravel(s, 0)...) == 123 {
				t.Fatalf("%v dim %d: the result shares its data with an operand", []int(s), dim)
			}
		}
	}
}

// unravel returns the row-major index of linear position i in a tensor of shape s.
func unravel(s shape.Shape, i int) []int {
	idx := make([]int, len(s))
	for d := len(s) - 1; d >= 0; d-- {
		idx[d] = i % s[d]
		i /= s[d]
	}
	return idx
}
