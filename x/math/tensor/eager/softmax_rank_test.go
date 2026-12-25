package eager

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"math/rand"
	"runtime"
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// softmaxShapes are the shapes the softmax tests run on, every dimension of each: ranks 1 to 4, with a dimension of 1.
var softmaxShapes = []shape.Shape{
	shape.NewShape(7),
	shape.NewShape(3, 5),
	shape.NewShape(2, 3, 4),
	shape.NewShape(2, 1, 3),
	shape.NewShape(2, 2, 3, 4),
}

// softmaxInput returns n random float32 values in [-3, 3).
func softmaxInput(n int, seed int64) []float32 {
	r := rand.New(rand.NewSource(seed))
	out := make([]float32, n)
	for i := range out {
		out[i] = r.Float32()*6 - 3
	}
	return out
}

// lanes calls f once per softmax lane of a row-major tensor of shape s along dim: the linear positions of the lane's
// elements, in order (outer x dim x inner).
func lanes(s shape.Shape, dim int, f func(pos []int)) {
	outer, inner := 1, 1
	for i := 0; i < dim; i++ {
		outer *= s[i]
	}
	for i := dim + 1; i < len(s); i++ {
		inner *= s[i]
	}
	pos := make([]int, s[dim])
	for o := 0; o < outer; o++ {
		for in := 0; in < inner; in++ {
			for k := range pos {
				pos[k] = (o*s[dim]+k)*inner + in
			}
			f(pos)
		}
	}
}

// refSoftmax is exp(x - max) / sum along dim, in float64, rounded to float32 at the end.
func refSoftmax(x []float32, s shape.Shape, dim int) []float32 {
	out := make([]float32, len(x))
	lanes(s, dim, func(pos []int) {
		m := math.Inf(-1)
		for _, p := range pos {
			m = math.Max(m, float64(x[p]))
		}
		sum := 0.0
		for _, p := range pos {
			sum += math.Exp(float64(x[p]) - m)
		}
		for _, p := range pos {
			out[p] = float32(math.Exp(float64(x[p])-m) / sum)
		}
	})
	return out
}

// refSoftmaxGrad is y * (g - sum(g * y)) along dim, in float64, rounded to float32 at the end; y is the softmax output.
func refSoftmaxGrad(y, g []float32, s shape.Shape, dim int) []float32 {
	out := make([]float32, len(y))
	lanes(s, dim, func(pos []int) {
		dot := 0.0
		for _, p := range pos {
			dot += float64(g[p]) * float64(y[p])
		}
		for _, p := range pos {
			out[p] = float32(float64(y[p]) * (float64(g[p]) - dot))
		}
	})
	return out
}

// softmaxTol is the largest absolute difference from the float64 reference that a float32 result may have.
const softmaxTol = 1e-6

// checkAgainst compares got, element by element in row-major order through At, with want: it records a failure with
// the largest difference when it is more than softmaxTol.
func checkAgainst(t *testing.T, got types.Tensor, want []float32) {
	t.Helper()
	if got == nil || !got.Shape().Equal(shapeOf(got)) {
		t.Fatalf("no result")
	}
	maxDiff, i := 0.0, 0
	eachIndex(got.Shape(), func(idx []int) {
		if d := math.Abs(got.At(idx...) - float64(want[i])); d > maxDiff || math.IsNaN(d) {
			maxDiff = d
		}
		i++
	})
	if !(maxDiff <= softmaxTol) {
		t.Errorf("largest difference from the float64 reference %g (limit %g)", maxDiff, float64(softmaxTol))
	}
}

func shapeOf(t types.Tensor) shape.Shape { return t.Shape() }

// guarded runs f and fails the test if it panics (the message says what it panicked with); it reports whether f returned.
func guarded(t *testing.T, f func()) bool {
	t.Helper()
	if p := runRecovered(f); p != nil {
		t.Errorf("panics: %v", p)
		return false
	}
	return true
}

// parentOtherwiseSentinel fails if the parent of a view holds anything but the sentinel outside the view's elements.
func parentOtherwiseSentinel(t *testing.T, parent, view types.Tensor) {
	t.Helper()
	other := 0
	for i := 0; i < parent.Size(); i++ {
		if parent.At(i) == viewSentinel() {
			other++
		}
	}
	if want := parent.Size() - view.Size(); other != want {
		t.Errorf("the parent holds %d sentinels outside the view, want %d: the destination wrote outside its view", other, want)
	}
}

func softmaxName(s shape.Shape, dim int, mode string) string {
	return fmt.Sprintf("%v dim %d %s", []int(s), dim, mode)
}

// Softmax along any dimension of a tensor of any rank equals the float64 reference exp(x - max) / sum along that
// dimension, for a destination of the shape, no destination, a destination view (a row view, a column view) and a
// receiver that is a column view.
func TestSoftmaxAnyRankAnyDim(t *testing.T) {
	defer deadline(t)()
	for si, s := range softmaxShapes {
		x := softmaxInput(s.Size(), int64(si))
		for dim := 0; dim < len(s); dim++ {
			want := refSoftmax(x, s, dim)
			t.Run(softmaxName(s, dim, "dst"), func(t *testing.T) {
				var got types.Tensor
				guarded(t, func() { got = FromArray(s, append([]float32(nil), x...)).Softmax(dim, New(types.FP32, s)) })
				if got != nil {
					checkAgainst(t, got, want)
				}
			})
			t.Run(softmaxName(s, dim, "no dst"), func(t *testing.T) {
				var got types.Tensor
				guarded(t, func() { got = FromArray(s, append([]float32(nil), x...)).Softmax(dim, nil) })
				if got != nil {
					checkAgainst(t, got, want)
				}
			})
			t.Run(softmaxName(s, dim, "receiver column view"), func(t *testing.T) {
				var got types.Tensor
				rv := columnViewOf(FromArray(s, append([]float32(nil), x...)))
				guarded(t, func() { got = rv.Softmax(dim, New(types.FP32, s)) })
				if got != nil {
					checkAgainst(t, got, want)
				}
			})
			t.Run(softmaxName(s, dim, "dst row view"), func(t *testing.T) {
				parent, dv := rowView(s, nil)
				if !guarded(t, func() { FromArray(s, append([]float32(nil), x...)).Softmax(dim, dv) }) {
					return
				}
				checkAgainst(t, dv, want)
				parentOtherwiseSentinel(t, parent, dv)
			})
			t.Run(softmaxName(s, dim, "dst column view"), func(t *testing.T) {
				parent, dv := columnView(s)
				if !guarded(t, func() { FromArray(s, append([]float32(nil), x...)).Softmax(dim, dv) }) {
					return
				}
				checkAgainst(t, dv, want)
				parentOtherwiseSentinel(t, parent, dv)
			})
		}
	}
}

// SoftmaxGrad along any dimension of a tensor of any rank equals y * (g - sum(g * y)) along that dimension in float64,
// for a destination of the shape, no destination, a destination view, and an output or a gradient that is a column view.
func TestSoftmaxGradAnyRankAnyDim(t *testing.T) {
	defer deadline(t)()
	for si, s := range softmaxShapes {
		for dim := 0; dim < len(s); dim++ {
			y := refSoftmax(softmaxInput(s.Size(), int64(si)), s, dim)
			g := softmaxInput(s.Size(), int64(100+si))
			want := refSoftmaxGrad(y, g, s, dim)
			out := func() Tensor { return FromArray(s, append([]float32(nil), y...)) }
			grad := func() Tensor { return FromArray(s, append([]float32(nil), g...)) }
			t.Run(softmaxName(s, dim, "grad dst"), func(t *testing.T) {
				var got types.Tensor
				guarded(t, func() { got = out().SoftmaxGrad(New(types.FP32, s), grad(), dim) })
				if got != nil {
					checkAgainst(t, got, want)
				}
			})
			t.Run(softmaxName(s, dim, "grad no dst"), func(t *testing.T) {
				var got types.Tensor
				guarded(t, func() { got = out().SoftmaxGrad(nil, grad(), dim) })
				if got != nil {
					checkAgainst(t, got, want)
				}
			})
			t.Run(softmaxName(s, dim, "grad output column view"), func(t *testing.T) {
				var got types.Tensor
				ov := columnViewOf(out())
				guarded(t, func() { got = ov.SoftmaxGrad(New(types.FP32, s), grad(), dim) })
				if got != nil {
					checkAgainst(t, got, want)
				}
			})
			t.Run(softmaxName(s, dim, "grad gradient column view"), func(t *testing.T) {
				var got types.Tensor
				gv := columnViewOf(grad())
				guarded(t, func() { got = out().SoftmaxGrad(New(types.FP32, s), gv, dim) })
				if got != nil {
					checkAgainst(t, got, want)
				}
			})
			t.Run(softmaxName(s, dim, "grad dst row view"), func(t *testing.T) {
				parent, dv := rowView(s, nil)
				if !guarded(t, func() { out().SoftmaxGrad(dv, grad(), dim) }) {
					return
				}
				checkAgainst(t, dv, want)
				parentOtherwiseSentinel(t, parent, dv)
			})
			t.Run(softmaxName(s, dim, "grad dst column view"), func(t *testing.T) {
				parent, dv := columnView(s)
				if !guarded(t, func() { out().SoftmaxGrad(dv, grad(), dim) }) {
					return
				}
				checkAgainst(t, dv, want)
				parentOtherwiseSentinel(t, parent, dv)
			})
		}
	}
}

// softmaxRank12Hash is, per GOARCH, the md5 of the float32 bits of Softmax and SoftmaxGrad on 300 random tensors of rank
// 1 and 2 (every dimension of each), taken from the code before the ranks above 2 were added: ranks 1 and 2 keep their
// results to the last bit. The hash depends on the architecture (arm64 fuses a multiply and an add that amd64 does not).
var softmaxRank12Hash = map[string]string{
	"arm64": "9f4ace3cdf43e6b585831ee6ec12ab83",
	"amd64": "d0ec9c394419cb2ff21319ca9a012979",
}

func TestSoftmaxRanks1And2Unchanged(t *testing.T) {
	defer deadline(t)()
	want, ok := softmaxRank12Hash[runtime.GOARCH]
	if !ok {
		t.Skipf("no hash taken on %s", runtime.GOARCH)
	}
	r := rand.New(rand.NewSource(39))
	h := md5.New()
	put := func(t types.Tensor) {
		eachIndex(t.Shape(), func(idx []int) {
			_ = binary.Write(h, binary.LittleEndian, math.Float32bits(float32(t.At(idx...))))
		})
	}
	for n := 0; n < 300; n++ {
		s := shape.NewShape(1 + r.Intn(40))
		if n%2 == 1 {
			s = shape.NewShape(1+r.Intn(9), 1+r.Intn(9))
		}
		for dim := 0; dim < len(s); dim++ {
			x := softmaxInput(s.Size(), int64(n))
			y := FromArray(s, append([]float32(nil), x...)).Softmax(dim, New(types.FP32, s))
			put(y)
			g := FromArray(s, softmaxInput(s.Size(), int64(1000+n)))
			put(y.(Tensor).SoftmaxGrad(New(types.FP32, s), g, dim))
		}
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != want {
		t.Errorf("hash of the rank 1 and 2 results %s, want %s", got, want)
	}
}
