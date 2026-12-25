package csv

import (
	"fmt"
	"math"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// TestMarshalTensorCharacterisation pins the CSV Marshal writes for tensors: 1D as one row, 2D as rows, with and without
// the col_N header, special float values, and every refusal. A refused tensor writes nothing (not even the "# dtype:"
// comment); the unsupported-dtype error names the dtype (FP64, INT32); a scalar (shape ()) tensor is one value; a tensor
// with a zero dimension is refused like an empty one.
func TestMarshalTensorCharacterisation(t *testing.T) {
	hdr := WithHeader(true)
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	const unsupported = "marshaller: marshal(csv): unsupported tensor dtype: %s: <nil>"
	const zeroDim = "marshaller: marshal(csv): tensor has a zero dimension: <nil>"
	for _, c := range []struct {
		name  string
		value any
		opts  []types.Option
		out   string
		err   string
		panic string
	}{
		{"1d", tensor.FromArray(tensor.NewShape(3), []float32{1.5, -2, 3}), nil, "# dtype: FP32\n1.5,-2,3\n", "", ""},
		{"1d header", tensor.FromArray(tensor.NewShape(3), []float32{1.5, -2, 3}), []types.Option{hdr}, "# dtype: FP32\ncol_0,col_1,col_2\n1.5,-2,3\n", "", ""},
		{"1d special values", tensor.FromArray(tensor.NewShape(4), []float32{nan, inf, 1e-7, 16777216}), nil, "# dtype: FP32\nNaN,+Inf,1e-07,1.6777216e+07\n", "", ""},
		{"2d", tensor.FromArray(tensor.NewShape(2, 3), []float32{1, 2, 3, 4, 5, 6}), nil, "# dtype: FP32\n1,2,3\n4,5,6\n", "", ""},
		{"2d header", tensor.FromArray(tensor.NewShape(2, 3), []float32{1, 2, 3, 4, 5, 6}), []types.Option{hdr}, "# dtype: FP32\ncol_0,col_1,col_2\n1,2,3\n4,5,6\n", "", ""},
		{"2d one row", tensor.FromArray(tensor.NewShape(1, 2), []float32{7, 8}), nil, "# dtype: FP32\n7,8\n", "", ""},
		{"2d column", tensor.FromArray(tensor.NewShape(3, 1), []float32{7, 8, 9}), []types.Option{hdr}, "# dtype: FP32\ncol_0\n7\n8\n9\n", "", ""},
		{"3d", tensor.FromArray(tensor.NewShape(1, 2, 2), []float32{1, 2, 3, 4}), nil, "", "marshaller: marshal(csv): tensor must be 1D or 2D for CSV: <nil>", ""},
		{"empty", tensor.Empty(types.FP32), nil, "", "marshaller: marshal(csv): empty tensor: <nil>", ""},
		{"fp64", tensor.FromArray(tensor.NewShape(2), []float64{1, 2}), nil, "", fmt.Sprintf(unsupported, "FP64"), ""},
		{"int32", tensor.FromArray(tensor.NewShape(2), []int32{1, 2}), nil, "", fmt.Sprintf(unsupported, "INT32"), ""},
		{"scalar", tensor.FromArray(tensor.NewShape(), []float32{1.5}), nil, "# dtype: FP32\n1.5\n", "", ""},
		{"scalar header", tensor.FromArray(tensor.NewShape(), []float32{1.5}), []types.Option{hdr}, "# dtype: FP32\ncol_0\n1.5\n", "", ""},
		{"zero rows", tensor.FromArray(tensor.NewShape(0, 3), []float32{}), nil, "", zeroDim, ""},
		{"zero cols", tensor.FromArray(tensor.NewShape(3, 0), []float32{}), nil, "", zeroDim, ""},
		{"zero length", tensor.FromArray(tensor.NewShape(0), []float32{}), nil, "", zeroDim, ""},
	} {
		var out string
		var err error
		var p any
		done := make(chan struct{})
		go func() { defer close(done); out, err, p = marshalToString(c.value, c.opts...) }()
		select {
		case <-done:
		case <-time.After(20 * time.Second):
			t.Fatalf("%s: did not finish within 20s", c.name)
		}
		gotErr, gotPanic := "", ""
		if err != nil {
			gotErr = err.Error()
		}
		if p != nil {
			gotPanic = fmt.Sprint(p)
		}
		if out != c.out || gotErr != c.err || gotPanic != c.panic {
			t.Errorf("%s: out %q err %q panic %q; want out %q err %q panic %q", c.name, out, gotErr, gotPanic, c.out, c.err, c.panic)
		}
	}
}
