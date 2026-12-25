package csv

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
)

type namedFloat float32

type namedString string

// sumOfTenthsAndFifths is 0.1+0.2 in float64, which is 0.30000000000000004 (the constant expression would be exact).
func sumOfTenthsAndFifths() float64 {
	a, b := 0.1, 0.2
	return a + b
}

func marshalToString(value any, opts ...types.Option) (out string, err error, panicked any) {
	defer func() { panicked = recover() }()
	var buf bytes.Buffer
	err = NewMarshaller().Marshal(&buf, value, opts...)
	return buf.String(), err, nil
}

// TestMarshalSliceCharacterisation pins the output of Marshal for slices and arrays of every element kind, both
// orientations, with and without a header; arrays and named element types are written like their plain slices, and an
// unsupported element type writes nothing.
func TestMarshalSliceCharacterisation(t *testing.T) {
	col := types.WithMetadata(map[string]string{"orientation": "column"})
	hdr := WithHeader(true)
	for _, c := range []struct {
		name  string
		value any
		opts  []types.Option
		out   string
		err   string
	}{
		{"f32 row", []float32{1.5, -2, 3}, nil, "# dtype: FP32\n1.5,-2,3\n", ""},
		{"f32 row header", []float32{1.5, -2, 3}, []types.Option{hdr}, "# dtype: FP32\ncol_0,col_1,col_2\n1.5,-2,3\n", ""},
		{"f32 col", []float32{1.5, -2, 3}, []types.Option{col}, "# dtype: FP32\n1.5\n-2\n3\n", ""},
		{"f32 col header", []float32{1.5, -2, 3}, []types.Option{col, hdr}, "# dtype: FP32\nvalue\n1.5\n-2\n3\n", ""},
		{"f64 row", []float64{1e-7, 2.25}, nil, "# dtype: FP64\n1e-07,2.25\n", ""},
		{"f64 row keeps float64 precision", []float64{sumOfTenthsAndFifths()}, nil, "# dtype: FP64\n0.30000000000000004\n", ""},
		{"f64 col header", []float64{1e-7, 2.25}, []types.Option{col, hdr}, "# dtype: FP64\nvalue\n1e-07\n2.25\n", ""},
		{"c64 row", []complex64{1 + 2i, 3 - 4i}, nil, "# dtype: C64\n1+2i,3-4i\n", ""},
		{"c64 col", []complex64{1 + 2i, 3 - 4i, -1i}, []types.Option{col}, "# dtype: C64\n1+2i\n3-4i\n0-1i\n", ""},
		{"int row", []int{1, -2}, nil, "1,-2\n", ""},
		{"int8 col", []int8{-128, 127}, []types.Option{col}, "# dtype: INT8\n-128\n127\n", ""},
		{"int16 row header", []int16{300, -300}, []types.Option{hdr}, "# dtype: INT16\ncol_0,col_1\n300,-300\n", ""},
		{"int32 col", []int32{70000}, []types.Option{col}, "# dtype: INT32\n70000\n", ""},
		{"int64 row", []int64{1 << 40}, nil, "1099511627776\n", ""},
		{"uint row", []uint{7, 8}, nil, "7,8\n", ""},
		{"uint8 col", []uint8{0, 255}, []types.Option{col}, "# dtype: UINT8\n0\n255\n", ""},
		{"uint16 row", []uint16{65535}, nil, "65535\n", ""},
		{"uint32 col header", []uint32{1, 2}, []types.Option{col, hdr}, "value\n1\n2\n", ""},
		{"uint64 row", []uint64{1 << 63}, nil, "9223372036854775808\n", ""},
		{"string row", []string{"a", "b,c", "d\"e"}, nil, "a,\"b,c\",\"d\"\"e\"\n", ""},
		{"string col header", []string{"a", "b,c"}, []types.Option{col, hdr}, "value\na\n\"b,c\"\n", ""},
		{"orientation other = row", []string{"a", "b"}, []types.Option{types.WithMetadata(map[string]string{"orientation": "diagonal"})}, "a,b\n", ""},
		{"header false", []string{"a"}, []types.Option{WithHeader(false)}, "a\n", ""},
		{"empty", []float32{}, nil, "", "marshaller: marshal(csv): empty slice: <nil>"},
		{"empty col", []string{}, []types.Option{col}, "", "marshaller: marshal(csv): empty slice: <nil>"},
		{"bool row", []bool{true}, nil, "", "marshaller: marshal(csv): unsupported slice element type: bool: <nil>"},
		{"bool col header", []bool{true}, []types.Option{col, hdr}, "", "marshaller: marshal(csv): unsupported slice element type: bool: <nil>"},
		{"struct row", []struct{ A int }{{1}}, nil, "", "marshaller: marshal(csv): unsupported slice element type: struct: <nil>"},
		{"array f32", [3]float32{1, 2, 3}, nil, "# dtype: FP32\n1,2,3\n", ""},
		{"array f64 col", [2]float64{0.5, 2}, []types.Option{col}, "# dtype: FP64\n0.5\n2\n", ""},
		{"array c64", [1]complex64{1 + 1i}, nil, "# dtype: C64\n1+1i\n", ""},
		{"array int", [2]int{1, 2}, nil, "1,2\n", ""},
		{"array string col", [2]string{"x", "y"}, []types.Option{col}, "x\ny\n", ""},
		{"named string row", []namedString{"p", "q"}, nil, "p,q\n", ""},
		{"named float row", []namedFloat{1, 2}, nil, "# dtype: FP32\n1,2\n", ""},
		{"named float col", []namedFloat{1, 2}, []types.Option{col}, "# dtype: FP32\n1\n2\n", ""},
		{"[]any row", []any{1, 2}, nil, "", "marshaller: marshal(csv): unsupported slice element type: interface: <nil>"},
	} {
		out, err, pan := marshalToString(c.value, c.opts...)
		gotErr := ""
		if err != nil {
			gotErr = err.Error()
		}
		if pan != nil {
			t.Errorf("%s: panic %v", c.name, pan)
			continue
		}
		if out != c.out || gotErr != c.err {
			t.Errorf("%s:\n got  %q | %q\n want %q | %q", c.name, out, gotErr, c.out, c.err)
		}
	}
}
