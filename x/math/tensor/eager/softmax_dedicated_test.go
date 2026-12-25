package eager

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// softmaxCase is a random tensor of rank 1 to 4 with values from a wide range (large positive and negative ones too, so
// exp underflows and the max shift matters) and a dimension to run along.
func softmaxCase(r *rand.Rand) (s shape.Shape, dim int, x, g []float32) {
	rank := 1 + r.Intn(4)
	s = make(shape.Shape, rank)
	size := 1
	for i := range s {
		s[i] = 1 + r.Intn(9)
		if rank <= 2 {
			s[i] = 1 + r.Intn(40)
		}
		size *= s[i]
	}
	dim = r.Intn(rank)
	scale := []float64{1, 10, 80}[r.Intn(3)]
	x, g = make([]float32, size), make([]float32, size)
	for i := range x {
		x[i] = float32(r.NormFloat64() * scale)
		g[i] = float32(r.NormFloat64())
	}
	return s, dim, x, g
}

func sameBits(a, b []float32) (int, bool) {
	if len(a) != len(b) {
		return -1, false
	}
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			return i, false
		}
	}
	return 0, true
}

// Softmax and SoftmaxGrad of ranks 1 and 2 give the bits of the dedicated fp32 kernels (Softmax1D, Softmax2DRows for
// dim 0, Softmax2DCols for dim 1, and their gradients), with and without a destination; ranks 3 and 4 give the bits of
// the general SoftmaxAxis and SoftmaxAxisGrad. 400 random tensors; the same bits on arm64 and amd64 (checked by running it).
func TestSoftmaxRanksMatchTheirKernels(t *testing.T) {
	defer deadline(t)()
	r := rand.New(rand.NewSource(41))
	for n := 0; n < 400; n++ {
		s, dim, x, g := softmaxCase(r)
		name := fmt.Sprintf("case %d shape %v dim %d", n, s, dim)

		// the reference: the kernel of the rank
		want := make([]float32, len(x))
		wantGrad := make([]float32, len(x))
		out := make([]float32, len(x))
		switch s.Rank() {
		case 1:
			fp32.Softmax1D(x, want, len(x))
			fp32.Softmax1D(x, out, len(x))
			fp32.Softmax1DGrad(wantGrad, g, out, len(x))
		case 2:
			copy(want, x)
			if dim == 0 {
				fp32.Softmax2DRows(want, s[0], s[1])
			} else {
				fp32.Softmax2DCols(want, s[0], s[1])
			}
			copy(out, want)
			if dim == 0 {
				fp32.Softmax2DRowsGrad(wantGrad, g, out, s[0], s[1])
			} else {
				fp32.Softmax2DColsGrad(wantGrad, g, out, s[0], s[1])
			}
		default:
			outer, n, inner := softmaxLane(s, dim)
			fp32.SoftmaxAxis(want, x, outer, n, inner)
			copy(out, want)
			fp32.SoftmaxAxisGrad(wantGrad, g, out, outer, n, inner)
		}

		tx := func() Tensor { return FromFloat32(s, append([]float32(nil), x...)) }
		// with a destination: the receiver is left alone
		dst := New(types.FP32, s)
		recv := tx()
		recv.Softmax(dim, dst)
		if i, ok := sameBits(dst.Data().([]float32), want); !ok {
			t.Fatalf("%s: Softmax into dst differs at %d: %v want %v", name, i, dst.Data().([]float32)[i], want[i])
		}
		if i, ok := sameBits(recv.Data().([]float32), x); !ok {
			t.Fatalf("%s: Softmax with a destination changed the receiver at %d", name, i)
		}
		// in place
		in := tx()
		in.Softmax(dim, nil)
		if i, ok := sameBits(in.Data().([]float32), want); !ok {
			t.Fatalf("%s: Softmax in place differs at %d", name, i)
		}
		// the gradient, with and without a destination
		output := FromFloat32(s, append([]float32(nil), out...))
		grad := FromFloat32(s, append([]float32(nil), g...))
		gd := New(types.FP32, s)
		output.SoftmaxGrad(gd, grad, dim)
		if i, ok := sameBits(gd.Data().([]float32), wantGrad); !ok {
			t.Fatalf("%s: SoftmaxGrad into dst differs at %d", name, i)
		}
		gn := output.SoftmaxGrad(nil, grad, dim)
		if i, ok := sameBits(gn.Data().([]float32), wantGrad); !ok {
			t.Fatalf("%s: SoftmaxGrad new differs at %d", name, i)
		}
	}
}
