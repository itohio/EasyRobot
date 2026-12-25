package yaml

import (
	"reflect"
	"testing"
)

// TestConvertSliceDataCharacterisation pins convertSliceData: each slice
// type takes the element kinds YAML can produce, anything else is left zero,
// and non-[]any data or unknown slice types pass through.
func TestConvertSliceDataCharacterisation(t *testing.T) {
	cases := []struct {
		name  string
		data  any
		typ   string
		want  any
		isErr bool
	}{
		{"nil data", nil, "[]float32", nil, true},
		{"already typed", []float32{1, 2}, "[]float32", []float32{1, 2}, false},
		{"unknown type returns the []any", []any{1, 2}, "[]uint8", []any{1, 2}, false},
		{"float32 from float64, int, other", []any{1.5, 2, "x", int64(3)}, "[]float32", []float32{1.5, 2, 0, 0}, false},
		{"float64 from float64, int, other", []any{1.5, 2, "x", int64(3)}, "[]float64", []float64{1.5, 2, 0, 0}, false},
		{"int from int, float64 (truncated), other", []any{4, -2.9, 2.9, "x", int64(3)}, "[]int", []int{4, -2, 2, 0, 0}, false},
		{"int64 from int64, int, float64, other", []any{int64(1) << 40, 7, -3.9, "x", int32(2)}, "[]int64", []int64{1 << 40, 7, -3, 0, 0}, false},
		{"int32 from int32, int, float64, other", []any{int32(5), 6, 7.9, "x", int64(2)}, "[]int32", []int32{5, 6, 7, 0, 0}, false},
		{"complex64 from pairs", []any{[]any{1.5, 2}, []any{3, 4.5}, []any{"x", 1.0}, []any{1.0, "y"}}, "[]complex64",
			[]complex64{complex(1.5, 2), complex(3, 4.5), complex(0, 1), complex(1, 0)}, false},
		{"complex64 ignores non-pairs", []any{[]any{1.0}, []any{1.0, 2.0, 3.0}, 5, "x"}, "[]complex64", []complex64{0, 0, 0, 0}, false},
		{"empty slice", []any{}, "[]float32", []float32{}, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := convertSliceData(tc.data, tc.typ)
			if tc.isErr {
				if err == nil || err.Error() != "nil slice data" {
					t.Fatalf("err = %v, want nil slice data", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("got %#v, want %#v", got, tc.want)
			}
		})
	}
}
