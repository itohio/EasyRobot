package eager

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// TestDataDoesNotAllocate: Data is called by every operation, a few times, so it must not allocate, for a tensor and for a
// view with an offset (a view's Data is a reslice of the parent's buffer, which has to be boxed in an `any` once, when the
// view is made, not at each call). Rule 24.
func TestDataDoesNotAllocate(t *testing.T) {
	defer deadline(t)()
	for _, dt := range []types.DataType{types.FP32, types.FP64, types.INT32, types.INT8} {
		parent := New(dt, shape.NewShape(8, 4))
		views := map[string]Tensor{
			"offset 0":        parent,
			"row view":        parent.Slice(nil, 0, 4, 4).(Tensor),
			"column view":     parent.Slice(nil, 1, 2, 2).(Tensor),
			"view of a view":  parent.Slice(nil, 0, 2, 6).(Tensor).Slice(nil, 0, 1, 3).(Tensor),
			"cloned row view": parent.Slice(nil, 0, 4, 4).(Tensor).Clone().(Tensor),
		}
		if dt == types.FP32 { // Reshape and Permute of a view work on float32 only
			views["permuted view"] = parent.Slice(nil, 0, 4, 4).(Tensor).Permute(nil, []int{1, 0}).(Tensor)
			views["reshaped view"] = parent.Slice(nil, 0, 4, 4).(Tensor).Reshape(nil, shape.NewShape(16)).(Tensor)
		}
		for name, v := range views {
			var sink any
			if n := testing.AllocsPerRun(100, func() { sink = v.Data() }); n != 0 {
				t.Errorf("%v %s: Data allocates %v times per call, want 0", dt, name, n)
			}
			_ = sink
			t.Logf("%v %s: Data allocates %v per call", dt, name, testing.AllocsPerRun(100, func() { sink = v.Data() }))
		}
	}
}

// TestCloneOfView: a clone of a view holds the view's values and is itself a tensor of its own (it must not start at a
// shifted place of the copied buffer).
func TestCloneOfView(t *testing.T) {
	defer deadline(t)()
	parent := New(types.FP32, shape.NewShape(4, 3))
	for i := 0; i < parent.Size(); i++ {
		parent.SetAt(float64(i), i)
	}
	for name, view := range map[string]Tensor{
		"row view":    parent.Slice(nil, 0, 2, 2).(Tensor),
		"column view": parent.Slice(nil, 1, 1, 2).(Tensor),
	} {
		clone := view.Clone().(Tensor)
		sh := view.Shape()
		for r := 0; r < sh[0]; r++ {
			for c := 0; c < sh[1]; c++ {
				if got, want := clone.At(r, c), view.At(r, c); got != want {
					t.Errorf("%s: clone[%d,%d] = %v, want %v", name, r, c, got, want)
				}
			}
		}
		clone.SetAt(-1, 0, 0)
		if view.At(0, 0) == -1 {
			t.Errorf("%s: the clone shares memory with the view", name)
		}
	}
}
