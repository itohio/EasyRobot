package types_test

import (
	"fmt"
	"testing"

	tt "github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types"
)

var allDataTypes = []tt.DataType{
	tt.INT64, tt.C128, tt.C64, tt.FP64, tt.INT32, tt.FP32, tt.INT,
	tt.INT16, tt.FP16, tt.INT8, tt.INT48, tt.UINT8,
}

// elem0 reads element 0 as float64 (real part for complex), ok=false for an
// unknown slice type.
func elem0(data any) (float64, bool) {
	switch s := data.(type) {
	case []float32:
		return float64(s[0]), true
	case []float64:
		return s[0], true
	case []int64:
		return float64(s[0]), true
	case []int:
		return float64(s[0]), true
	case []int32:
		return float64(s[0]), true
	case []int16:
		return float64(s[0]), true
	case []int8:
		return float64(s[0]), true
	case []uint8:
		return float64(s[0]), true
	case []complex64:
		return float64(real(s[0])), true
	}
	return 0, false
}

func fill(data any, v int) {
	switch s := data.(type) {
	case []float32:
		s[0], s[1] = float32(v), float32(v)
	case []float64:
		s[0], s[1] = float64(v), float64(v)
	case []int64:
		s[0], s[1] = int64(v), int64(v)
	case []int:
		s[0], s[1] = v, v
	case []int32:
		s[0], s[1] = int32(v), int32(v)
	case []int16:
		s[0], s[1] = int16(v), int16(v)
	case []int8:
		s[0], s[1] = int8(v), int8(v)
	case []uint8:
		s[0], s[1] = uint8(v), uint8(v)
	case []complex64:
		s[0], s[1] = complex(float32(v), 0), complex(float32(v), 0)
	}
}

// Every DataType that has a Go slice must be accepted by CastClampedAny,
// CopyClampedAny and CopyClampedStridedAny as both source and destination, and
// the value must arrive. A DataType without a slice (MakeTensorData is nil) must
// be one of the known unrepresented ones. ConvertAny scales ranges, which has no
// defined meaning for uint8, so it is the one documented rejection.
func TestDataTypeListsAgree(t *testing.T) {
	type entry struct {
		dt   tt.DataType
		name string
	}
	var have []entry
	for _, dt := range allDataTypes {
		data := tt.MakeTensorData(dt, 4)
		if data == nil {
			if dt != tt.C128 && dt != tt.FP16 {
				t.Errorf("dtype %d has no Go slice and is not a known unrepresented type", dt)
			}
			continue
		}
		have = append(have, entry{dt, fmt.Sprintf("%T", data)})
	}
	if len(have) != 10 {
		t.Fatalf("%d dtypes have a slice, want 10", len(have))
	}

	for _, a := range have {
		for _, b := range have {
			src := tt.MakeTensorData(a.dt, 4)
			dst := tt.MakeTensorData(b.dt, 4)
			label := a.name + " -> " + b.name

			fill(src, 7)
			fill(dst, 0)
			if types.CastClampedAny(dst, src) == nil {
				t.Errorf("CastClampedAny %s returned nil", label)
			} else if v, _ := elem0(dst); v != 7 {
				t.Errorf("CastClampedAny %s: dst[0] = %v, want 7", label, v)
			}

			fill(dst, 0)
			types.CopyClampedAny(dst, src, 2)
			if v, _ := elem0(dst); v != 7 {
				t.Errorf("CopyClampedAny %s: dst[0] = %v, want 7", label, v)
			}

			fill(dst, 0)
			types.CopyClampedStridedAny(dst, src, []int{2}, []int{1}, []int{1})
			if v, _ := elem0(dst); v != 7 {
				t.Errorf("CopyClampedStridedAny %s: dst[0] = %v, want 7", label, v)
			}

			fill(dst, 0)
			types.CastClampedStridedAny(dst, src, []int{2}, []int{1}, []int{1})
			if v, _ := elem0(dst); v != 7 {
				t.Errorf("CastClampedStridedAny %s: dst[0] = %v, want 7", label, v)
			}

			fill(dst, 0)
			got := types.ConvertAny(dst, src)
			if uint8Involved := a.dt == tt.UINT8 || b.dt == tt.UINT8; uint8Involved && got != nil {
				t.Errorf("ConvertAny %s = non-nil, want the documented uint8 rejection (nil)", label)
			} else if !uint8Involved && got == nil {
				t.Errorf("ConvertAny %s returned nil", label)
			}
		}
	}
}
