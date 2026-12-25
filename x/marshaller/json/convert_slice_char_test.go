package json

import (
	"fmt"
	"math"
	"strings"
	"testing"
)

func convertOf(data any, typ string) string {
	got, err := convertSliceData(data, typ)
	if err != nil {
		return "error: " + err.Error()
	}
	return fmt.Sprintf("%T %v", got, got)
}

// TestConvertSliceDataCharacterisation pins how the []any that JSON decoding makes of a numeric array becomes the slice
// type its SliceType names. An element that is not a number (and a complex entry that is not a [real, imag] pair of
// numbers) is an error. Pinned oddities, not endorsed: floats are converted with Go's conversion, so int types truncate
// toward zero and out-of-range values are implementation-defined (not pinned); an unknown SliceType returns the []any
// unchanged. JSON decodes every number to float64 first, so an int64 above 2^53 is already rounded when it gets here.
func TestConvertSliceDataCharacterisation(t *testing.T) {
	nums := []any{1.5, -2.9, 3.0}
	for _, c := range []struct {
		name string
		data any
		typ  string
		want string
	}{
		{"float32", nums, "[]float32", "[]float32 [1.5 -2.9 3]"},
		{"float64", nums, "[]float64", "[]float64 [1.5 -2.9 3]"},
		{"int truncates toward zero", nums, "[]int", "[]int [1 -2 3]"},
		{"int64", nums, "[]int64", "[]int64 [1 -2 3]"},
		{"int32", nums, "[]int32", "[]int32 [1 -2 3]"},
		{"a string is an error", []any{1.0, "x", 4.0}, "[]float64", "error: slice element 1 is string, want a number"},
		{"null is an error", []any{1.0, 2.0, nil}, "[]int", "error: slice element 2 is <nil>, want a number"},
		{"bool is an error", []any{true}, "[]float32", "error: slice element 0 is bool, want a number"},
		{"nested array is an error", []any{1.0, []any{2.0}}, "[]int64", "error: slice element 1 is []interface {}, want a number"},
		{"object is an error", []any{map[string]any{}}, "[]int32", "error: slice element 0 is map[string]interface {}, want a number"},
		{"empty", []any{}, "[]int", "[]int []"},
		{"complex64 pairs", []any{[]any{1.0, 2.0}, []any{-3.5, 0.0}}, "[]complex64", "[]complex64 [(1+2i) (-3.5+0i)]"},
		{"complex64 short pair", []any{[]any{1.0, 2.0}, []any{1.0}}, "[]complex64", "error: slice element 1 is not a [real, imag] pair"},
		{"complex64 long pair", []any{[]any{1.0, 2.0, 3.0}}, "[]complex64", "error: slice element 0 is not a [real, imag] pair"},
		{"complex64 number", []any{5.0}, "[]complex64", "error: slice element 0 is not a [real, imag] pair"},
		{"complex64 string real part", []any{[]any{"a", 2.0}}, "[]complex64", "error: slice element 0: real part is string, want a number"},
		{"complex64 string imaginary part", []any{[]any{1.0, "b"}}, "[]complex64", "error: slice element 0: imaginary part is string, want a number"},
		{"unknown type returns the data", nums, "[]uint8", "[]interface {} [1.5 -2.9 3]"},
		{"empty type returns the data", nums, "", "[]interface {} [1.5 -2.9 3]"},
		{"already typed", []float32{1, 2}, "[]float64", "[]float32 [1 2]"},
		{"already typed, unknown type", "text", "whatever", "string text"},
		{"nil data", nil, "[]float32", "error: nil slice data"},
	} {
		if got := convertOf(c.data, c.typ); got != c.want {
			t.Errorf("%s: %s, want %s", c.name, got, c.want)
		}
	}
	// NaN and infinities pass through the float conversions
	got, _ := convertSliceData([]any{math.Inf(1), math.NaN()}, "[]float32")
	if f := got.([]float32); !math.IsInf(float64(f[0]), 1) || !math.IsNaN(float64(f[1])) {
		t.Errorf("Inf and NaN became %v", f)
	}
}

// A document whose slice has a null in it fails to unmarshal; it used to give a slice with a 0 where the null was.
func TestUnmarshalSliceWithNullIsAnError(t *testing.T) {
	doc := `{"kind":"slice","slice_type":"[]float64","slice_data":[1,null,3]}`
	var got []float64
	err := NewUnmarshaller().Unmarshal(strings.NewReader(doc), &got)
	if err == nil || !strings.Contains(err.Error(), "slice element 1 is <nil>, want a number") {
		t.Errorf("error %v, slice %v", err, got)
	}
}
