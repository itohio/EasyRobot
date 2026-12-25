package json

import (
	"fmt"
	"math"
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
// type its SliceType names. Pinned oddities, not endorsed: elements that are not float64 (and complex entries that are
// not a two-element array) become zero without an error; floats are converted with Go's conversion, so int types
// truncate toward zero and out-of-range values are implementation-defined (not pinned); an unknown SliceType returns the
// []any unchanged.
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
		{"non-numbers become zero", []any{1.0, "x", nil, true, 4.0}, "[]float64", "[]float64 [1 0 0 0 4]"},
		{"empty", []any{}, "[]int", "[]int []"},
		{"complex64 pairs", []any{[]any{1.0, 2.0}, []any{-3.5, 0.0}}, "[]complex64", "[]complex64 [(1+2i) (-3.5+0i)]"},
		{"complex64 bad entries", []any{[]any{1.0}, []any{1.0, 2.0, 3.0}, 5.0, []any{"a", 2.0}, []any{1.0, "b"}}, "[]complex64", "[]complex64 [(0+0i) (0+0i) (0+0i) (0+2i) (1+0i)]"},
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
