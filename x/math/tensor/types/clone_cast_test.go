package types

import (
	"fmt"
	"reflect"
	"testing"
)

func sevens(dt DataType) any {
	d := MakeTensorData(dt, 3)
	switch s := d.(type) {
	case []float32:
		s[0], s[1], s[2] = 7, 7, 7
	case []float64:
		s[0], s[1], s[2] = 7, 7, 7
	case []complex64:
		s[0], s[1], s[2] = 7, 7, 7
	case []int:
		s[0], s[1], s[2] = 7, 7, 7
	case []int64:
		s[0], s[1], s[2] = 7, 7, 7
	case []int32:
		s[0], s[1], s[2] = 7, 7, 7
	case []int16:
		s[0], s[1], s[2] = 7, 7, 7
	case []int8:
		s[0], s[1], s[2] = 7, 7, 7
	case []uint8:
		s[0], s[1], s[2] = 7, 7, 7
	}
	return d
}

// CloneTensorDataTo never hands back zero data: every pair of dtypes that has a
// Go slice carries the values across, and anything else is nil.
func TestCloneTensorDataTo_EveryPairCarriesValues(t *testing.T) {
	dts := []DataType{FP32, FP64, C64, INT, INT64, INT32, INT16, INT8, UINT8}
	for _, from := range dts {
		for _, to := range dts {
			src := sevens(from)
			got := CloneTensorDataTo(to, src)
			label := fmt.Sprintf("%T -> %T", src, MakeTensorData(to, 0))
			if got == nil {
				t.Errorf("%s: nil", label)
				continue
			}
			if want := sevens(to); !reflect.DeepEqual(got, want) {
				t.Errorf("%s = %v, want %v", label, got, want)
			}
		}
	}
}

func TestCloneTensorDataTo_Uint8Values(t *testing.T) {
	if got, want := CloneTensorDataTo(FP32, []uint8{0, 1, 200, 255}), []float32{0, 1, 200, 255}; !reflect.DeepEqual(got, want) {
		t.Errorf("uint8 -> FP32 = %v, want %v", got, want)
	}
	if got, want := CloneTensorDataTo(UINT8, []float32{-4, 3.9, 300}), []uint8{0, 3, 255}; !reflect.DeepEqual(got, want) {
		t.Errorf("FP32 -> UINT8 = %v, want %v", got, want)
	}
	if got, want := CloneTensorDataTo(INT8, []uint8{5, 200}), []int8{5, 127}; !reflect.DeepEqual(got, want) {
		t.Errorf("uint8 -> INT8 = %v, want %v", got, want)
	}
}

func TestCloneTensorDataTo_UnsupportedIsNilNotZeros(t *testing.T) {
	src := []float32{1, 2, 3}
	for _, dt := range []DataType{FP16, C128, DT_UNKNOWN} {
		if got := CloneTensorDataTo(dt, src); got != nil {
			t.Errorf("destination %d = %v, want nil", dt, got)
		}
	}
	if got := CloneTensorDataTo(FP32, []uint16{1, 2}); got != nil {
		t.Errorf("uint16 source = %v, want nil", got)
	}
	if got := CloneTensorDataTo(FP32, []string{"a"}); got != nil {
		t.Errorf("string source = %v, want nil", got)
	}
}
