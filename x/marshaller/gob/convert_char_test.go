package gob

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

func decodeTensor(gt gobTensor, factory func(tensor.DataType, types.Shape) tensor.Tensor) (t tensor.Tensor, panicked any) {
	defer func() { panicked = recover() }()
	t, err := gobToTensor(gt, factory)
	if err != nil {
		return nil, err
	}
	return t, nil
}

// TestGobToTensorCharacterisation pins which Data a decoded tensor takes from the gob struct; data that does not fit is
// an error (decode_errors_test.go).
func TestGobToTensorCharacterisation(t *testing.T) {
	for _, c := range []struct {
		name  string
		dt    tensor.DataType
		data  any
		want  string // fmt of the tensor's data
		dtype tensor.DataType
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
	} {
		got, pan := decodeTensor(gobTensor{DataType: uint8(c.dt), Shape: []int{2, 2}, Data: c.data}, nil)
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
	factory := func(dt tensor.DataType, s types.Shape) tensor.Tensor {
		calls = append(calls, fmt.Sprint(dt, s))
		return tensor.New(dt, s)
	}
	got, pan := decodeTensor(gobTensor{DataType: uint8(types.INT16), Shape: []int{3}, Data: []int16{7, 8, 9}}, factory)
	if pan != nil || fmt.Sprint(got.Data()) != "[7 8 9]" || len(calls) != 1 || calls[0] != fmt.Sprint(types.INT16, types.Shape{3}) {
		t.Errorf("panic %v data %v calls %v", pan, got, calls)
	}
}

func convertTensor(gt gobTensor, dest tensor.DataType) (t tensor.Tensor, err error, panicked any) {
	defer func() { panicked = recover() }()
	t, err = gobToTensorWithConversion(gt, dest, nil)
	return t, err, nil
}

// Float to integer truncates toward zero; every destination type works (decode_errors_test.go covers the rest).
func TestGobToTensorWithConversionCharacterisation(t *testing.T) {
	src := gobTensor{DataType: uint8(types.FP32), Shape: []int{2, 2}, Data: []float32{1.9, -2.9, 3, 4}}
	for _, c := range []struct {
		name string
		gt   gobTensor
		dest tensor.DataType
		want string // data, or the error text
		dt   tensor.DataType
	}{
		{"no conversion", src, 0, "[1.9 -2.9 3 4]", types.FP32},
		{"same type", src, types.FP32, "[1.9 -2.9 3 4]", types.FP32},
		{"to fp64", src, types.FP64, "[1.899999976158142 -2.9000000953674316 3 4]", types.FP64},
		{"to int8 truncates", src, types.INT8, "[1 -2 3 4]", types.INT8},
		{"to int16 truncates", src, types.INT16, "[1 -2 3 4]", types.INT16},
		{"to int32 truncates", src, types.INT32, "[1 -2 3 4]", types.INT32},
		{"to int64 truncates", src, types.INT64, "[1 -2 3 4]", types.INT64},
		{"to int truncates", src, types.INT, "[1 -2 3 4]", types.INT},
		{"to c64", src, types.C64, "[(1.9+0i) (-2.9+0i) (3+0i) (4+0i)]", types.C64},
		{"empty shape", gobTensor{DataType: uint8(types.FP32)}, 0, "empty tensor shape", 0},
	} {
		got, err, pan := convertTensor(c.gt, c.dest)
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
