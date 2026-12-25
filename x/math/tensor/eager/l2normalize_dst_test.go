package eager

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// TestL2NormalizeWithDestination checks the result of L2Normalize written to a dst (computed in the dst, without a
// temporary tensor) against a float64 reference, for the vector and for the rows and the columns of a matrix, with
// a zero row or column (which stays zero), and with dst the receiver itself.
func TestL2NormalizeWithDestination(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		name string
		dims []int
		dim  int
		zero int // index of the row (dim 0) or column (dim 1) set to zero; -1 for none
	}{
		{"vector", []int{7}, 0, -1},
		{"zero vector", []int{5}, 0, 0},
		{"rows", []int{4, 6}, 0, -1},
		{"rows with a zero row", []int{4, 6}, 0, 2},
		{"columns", []int{4, 6}, 1, -1},
		{"columns with a zero column", []int{4, 6}, 1, 3},
		{"single column", []int{5, 1}, 1, -1},
	} {
		src := zzValues(c.dims...)
		if c.zero >= 0 {
			zeroLine(src, c.dims, c.dim, c.zero)
		}
		want := l2Reference(src, c.dims, c.dim)

		in := FromFloat32(shape.NewShape(c.dims...), append([]float32(nil), src...))
		dst := New(types.FP32, shape.NewShape(c.dims...))
		got := in.L2Normalize(dst, c.dim)
		if &f32(got)[0] != &f32(dst)[0] {
			t.Errorf("%s: did not return dst", c.name)
		}
		assertNear(t, c.name+": dst", f32(dst), want)
		assertNear(t, c.name+": the receiver must be unchanged", in.Data().([]float32), toF64(src))

		// dst is the receiver: normalized in place.
		self := FromFloat32(shape.NewShape(c.dims...), append([]float32(nil), src...))
		self.L2Normalize(self, c.dim)
		assertNear(t, c.name+": in place", self.Data().([]float32), want)
	}
}

func zzValues(dims ...int) []float32 {
	n := shape.NewShape(dims...).Size()
	v := make([]float32, n)
	for i := range v {
		v[i] = float32((i*37)%23)/5 - 2
	}
	return v
}

// zeroLine sets row (dim 0) or column (dim 1) k of the matrix, or the whole vector, to zero.
func zeroLine(v []float32, dims []int, dim, k int) {
	if len(dims) == 1 {
		for i := range v {
			v[i] = 0
		}
		return
	}
	M, N := dims[0], dims[1]
	for i := 0; i < M; i++ {
		for j := 0; j < N; j++ {
			if (dim == 0 && i == k) || (dim == 1 && j == k) {
				v[i*N+j] = 0
			}
		}
	}
}

func toF64(v []float32) []float64 {
	out := make([]float64, len(v))
	for i, x := range v {
		out[i] = float64(x)
	}
	return out
}

// l2Reference is v scaled to unit L2 norm per vector, row (dim 0) or column (dim 1), in float64.
func l2Reference(v []float32, dims []int, dim int) []float64 {
	out := toF64(v)
	if len(dims) == 1 {
		scaleLine(out, 1, 0, len(out))
		return out
	}
	M, N := dims[0], dims[1]
	if dim == 0 {
		for i := 0; i < M; i++ {
			scaleLine(out, 1, i*N, N)
		}
		return out
	}
	for j := 0; j < N; j++ {
		scaleLine(out, N, j, M)
	}
	return out
}

func scaleLine(v []float64, step, start, n int) {
	var sum float64
	for i := 0; i < n; i++ {
		x := v[start+i*step]
		sum += x * x
	}
	if sum == 0 {
		return
	}
	norm := math.Sqrt(sum)
	for i := 0; i < n; i++ {
		v[start+i*step] /= norm
	}
}

func assertNear(t *testing.T, what string, got []float32, want []float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s: %d elements, want %d", what, len(got), len(want))
		return
	}
	for i := range want {
		if math.Abs(float64(got[i])-want[i]) > 1e-5 {
			t.Errorf("%s: element %d is %v, want %v", what, i, got[i], want[i])
			return
		}
	}
}
