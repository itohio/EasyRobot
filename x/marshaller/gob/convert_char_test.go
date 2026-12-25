package gob

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

func decodeTensor(gt gobTensor, factory func(types.DataType, types.Shape) types.Tensor) (t types.Tensor, panicked any) {
	defer func() { panicked = recover() }()
	return gobToTensor(gt, factory), nil
}

// TestGobToTensorCharacterisation pins which Data a decoded tensor takes from the gob struct. Pinned oddities, not
// endorsed: Data of another element type than the DataType names is dropped silently (the tensor stays zero), short
// Data fills a prefix and long Data is cut, and a DataType that tensor.New does not know (FP16) panics.
func TestGobToTensorCharacterisation(t *testing.T) {
	for _, c := range []struct {
		name  string
		dt    types.DataType
		data  any
		want  string // fmt of the tensor's data; "panic" when tensor.New panics
		dtype types.DataType
	}{
		{"fp32", types.FP32, []float32{1, 2, 3, 4}, "[1 2 3 4]", types.FP32},
		{"fp64", types.FP64, []float64{1, 2, 3, 4}, "[1 2 3 4]", types.FP64},
		{"int8", types.INT8, []int8{1, 2, 3, 4}, "[1 2 3 4]", types.INT8},
		{"int16", types.INT16, []int16{1, 2, 3, 4}, "[1 2 3 4]", types.INT16},
		{"int32", types.INT32, []int32{1, 2, 3, 4}, "[1 2 3 4]", types.INT32},
		{"int64", types.INT64, []int64{1, 2, 3, 4}, "[1 2 3 4]", types.INT64},
		{"int", types.INT, []int{1, 2, 3, 4}, "[1 2 3 4]", types.INT},
		{"uint8", types.UINT8, []uint8{1, 2, 3, 4}, "[1 2 3 4]", types.UINT8},
		{"c64", types.C64, []complex64{1, 2i, 3, 4}, "[(1+0i) (0+2i) (3+0i) (4+0i)]", types.C64},
		{"fp32 data of another type", types.FP32, []float64{1, 2, 3, 4}, "[0 0 0 0]", types.FP32},
		{"fp32 short data", types.FP32, []float32{1, 2}, "[1 2 0 0]", types.FP32},
		{"fp32 long data", types.FP32, []float32{1, 2, 3, 4, 5, 6}, "[1 2 3 4]", types.FP32},
		{"fp32 nil data", types.FP32, nil, "[0 0 0 0]", types.FP32},
		{"fp16", types.FP16, []float32{1, 2, 3, 4}, "panic", 0},
	} {
		got, pan := decodeTensor(gobTensor{DataType: uint8(c.dt), Shape: []int{2, 2}, Data: c.data}, nil)
		if c.want == "panic" {
			if pan == nil {
				t.Errorf("%s: no panic", c.name)
			}
			continue
		}
		if pan != nil || got == nil {
			t.Errorf("%s: panic %v tensor %v", c.name, pan, got)
			continue
		}
		if s := fmt.Sprint(got.Data()); s != c.want || got.DataType() != c.dtype || fmt.Sprint(got.Shape()) != "[2 2]" {
			t.Errorf("%s: dtype %v shape %v data %s, want dtype %v shape [2 2] data %s", c.name, got.DataType(), got.Shape(), s, c.dtype, c.want)
		}
	}
	if got, _ := decodeTensor(gobTensor{DataType: uint8(types.FP32)}, nil); got != nil {
		t.Errorf("an empty shape gave %v, want nil", got)
	}
}

func TestGobToTensorUsesTheFactory(t *testing.T) {
	var calls []string
	factory := func(dt types.DataType, s types.Shape) types.Tensor {
		calls = append(calls, fmt.Sprint(dt, s))
		return tensor.New(dt, s)
	}
	got, pan := decodeTensor(gobTensor{DataType: uint8(types.INT16), Shape: []int{3}, Data: []int16{7, 8, 9}}, factory)
	if pan != nil || fmt.Sprint(got.Data()) != "[7 8 9]" || len(calls) != 1 || calls[0] != fmt.Sprint(types.INT16, types.Shape{3}) {
		t.Errorf("panic %v data %v calls %v", pan, got, calls)
	}
}

func convertTensor(gt gobTensor, dest types.DataType) (t types.Tensor, err error, panicked any) {
	defer func() { panicked = recover() }()
	t, err = gobToTensorWithConversion(gt, dest, nil)
	return t, err, nil
}

// Pinned defect, not fixed: converting to INT32, INT64, INT, UINT8 or C64 panics in the element-wise copy (eager's SetAt
// supports FP64, INT8 and INT16 as destinations here), and float to integer truncates toward zero.
func TestGobToTensorWithConversionCharacterisation(t *testing.T) {
	src := gobTensor{DataType: uint8(types.FP32), Shape: []int{2, 2}, Data: []float32{1.9, -2.9, 3, 4}}
	for _, c := range []struct {
		name string
		gt   gobTensor
		dest types.DataType
		want string // data, or the error text
		dt   types.DataType
	}{
		{"no conversion", src, 0, "[1.9 -2.9 3 4]", types.FP32},
		{"same type", src, types.FP32, "[1.9 -2.9 3 4]", types.FP32},
		{"to fp64", src, types.FP64, "[1.899999976158142 -2.9000000953674316 3 4]", types.FP64},
		{"to int8 truncates", src, types.INT8, "[1 -2 3 4]", types.INT8},
		{"to int16 truncates", src, types.INT16, "[1 -2 3 4]", types.INT16},
		{"to int32", src, types.INT32, "panic", 0},
		{"to int64", src, types.INT64, "panic", 0},
		{"to int", src, types.INT, "panic", 0},
		{"to uint8", src, types.UINT8, "panic", 0},
		{"to c64", src, types.C64, "panic", 0},
		{"empty shape", gobTensor{DataType: uint8(types.FP32)}, 0, "empty tensor shape", 0},
	} {
		got, err, pan := convertTensor(c.gt, c.dest)
		if c.want == "panic" {
			if pan == nil {
				t.Errorf("%s: no panic", c.name)
			}
			continue
		}
		if pan != nil {
			t.Errorf("%s: panic %v", c.name, pan)
			continue
		}
		if err != nil {
			if err.Error() != c.want {
				t.Errorf("%s: error %q, want %q", c.name, err, c.want)
			}
			continue
		}
		if s := fmt.Sprint(got.Data()); s != c.want || got.DataType() != c.dt {
			t.Errorf("%s: dtype %v data %s, want dtype %v data %s", c.name, got.DataType(), s, c.dt, c.want)
		}
	}
}
