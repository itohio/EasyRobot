package gob

import (
	"bytes"
	"encoding/gob"
	"fmt"
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// stream encodes v the way Marshal does.
func stream(t *testing.T, v *gobValue) *bytes.Buffer {
	t.Helper()
	var buf bytes.Buffer
	if err := gob.NewEncoder(&buf).Encode(v); err != nil {
		t.Fatal(err)
	}
	return &buf
}

// unmarshalTensor decodes a stream holding gt; a panic is reported as an error that says so.
func unmarshalTensor(t *testing.T, gt gobTensor, opts ...types.Option) (got tensor.Tensor, err error) {
	t.Helper()
	defer func() {
		if r := recover(); r != nil {
			got, err = nil, fmt.Errorf("PANIC: %v", r)
		}
	}()
	err = NewUnmarshaller().Unmarshal(stream(t, &gobValue{Kind: "tensor", Tensor: &gt}), &got, opts...)
	return got, err
}

// A tensor whose data does not fit its header is an error, never a tensor that is silently zero, cut or padded, and a
// header with a data type this package cannot hold is an error, not a panic.
func TestUnmarshalRefusesTensorDataThatDoesNotMatch(t *testing.T) {
	for _, c := range []struct {
		name string
		gt   gobTensor
		want string
	}{
		{"data of another element type", gobTensor{DataType: uint8(types.FP32), Shape: []int{2, 2}, Data: []float64{1, 2, 3, 4}}, "tensor data is []float64, want []float32"},
		{"short data", gobTensor{DataType: uint8(types.FP32), Shape: []int{2, 2}, Data: []float32{1, 2}}, "tensor data has 2 elements, shape [2 2] needs 4"},
		{"long data", gobTensor{DataType: uint8(types.INT16), Shape: []int{2}, Data: []int16{1, 2, 3}}, "tensor data has 3 elements, shape [2] needs 2"},
		{"no data", gobTensor{DataType: uint8(types.FP32), Shape: []int{2, 2}}, "tensor data is <nil>, want []float32"},
		{"FP16", gobTensor{DataType: uint8(types.FP16), Shape: []int{2}, Data: []float32{1, 2}}, "unsupported tensor data type 9"},
		{"unknown type", gobTensor{DataType: 99, Shape: []int{2}, Data: []float32{1, 2}}, "unsupported tensor data type 99"},
	} {
		got, err := unmarshalTensor(t, c.gt)
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: error %v (tensor %v), want one containing %q", c.name, err, got, c.want)
		}
	}
}

// Conversion to another data type works for every pair of types this package holds (a float is truncated toward zero
// into an integer type; the values here fit every type), refuses a complex source for a real destination, and refuses a destination it does not hold.
func TestUnmarshalConvertsBetweenAllSupportedTypes(t *testing.T) {
	real := gobTensor{DataType: uint8(types.FP32), Shape: []int{4}, Data: []float32{1.5, 2.9, 3, 100.5}}
	for _, c := range []struct {
		dest tensor.DataType
		want string
	}{
		{types.FP32, "[1.5 2.9 3 100.5]"},
		{types.FP64, "[1.5 2.9000000953674316 3 100.5]"},
		{types.INT8, "[1 2 3 100]"},
		{types.INT16, "[1 2 3 100]"},
		{types.INT32, "[1 2 3 100]"},
		{types.INT64, "[1 2 3 100]"},
		{types.INT, "[1 2 3 100]"},
		{types.UINT8, "[1 2 3 100]"},
		{types.C64, "[(1.5+0i) (2.9+0i) (3+0i) (100.5+0i)]"},
	} {
		got, err := unmarshalTensor(t, real, types.WithDestinationType(c.dest))
		if err != nil {
			t.Errorf("FP32 to %v: %v", c.dest, err)
			continue
		}
		if s := fmt.Sprint(got.Data()); s != c.want || got.DataType() != c.dest {
			t.Errorf("FP32 to %v: dtype %v data %s, want %s", c.dest, got.DataType(), s, c.want)
		}
	}
	// an integer source and a complex source
	got, err := unmarshalTensor(t, gobTensor{DataType: uint8(types.INT32), Shape: []int{2}, Data: []int32{-7, 9}}, types.WithDestinationType(types.FP64))
	if err != nil || fmt.Sprint(got.Data()) != "[-7 9]" {
		t.Errorf("INT32 to FP64: %v %v", got, err)
	}
	cx := gobTensor{DataType: uint8(types.C64), Shape: []int{2}, Data: []complex64{1 + 2i, 3}}
	got, err = unmarshalTensor(t, cx, types.WithDestinationType(types.C64))
	if err != nil || fmt.Sprint(got.Data()) != "[(1+2i) (3+0i)]" {
		t.Errorf("C64 to C64: %v %v", got, err)
	}
	if _, err = unmarshalTensor(t, cx, types.WithDestinationType(types.FP32)); err == nil || !strings.Contains(err.Error(), "cannot convert complex to real") {
		t.Errorf("C64 to FP32: %v, want the complex to real error", err)
	}
	for _, dest := range []tensor.DataType{types.FP16, 99} {
		if _, err := unmarshalTensor(t, real, types.WithDestinationType(dest)); err == nil || !strings.Contains(err.Error(), fmt.Sprintf("unsupported tensor data type %d", dest)) {
			t.Errorf("FP32 to %v: %v, want the unsupported type error", dest, err)
		}
	}
}

// A value that none of the encoders handles used to be written as an empty "generic" record that no unmarshaller can
// read back; now Marshal says so and writes nothing.
func TestMarshalRefusesAValueItCannotWrite(t *testing.T) {
	for _, v := range []any{"hello", 42, struct{ A int }{1}, map[string]int{"a": 1}} {
		var buf bytes.Buffer
		err := NewMarshaller().Marshal(&buf, v)
		if err == nil || !strings.Contains(err.Error(), fmt.Sprintf("unsupported value type %T", v)) {
			t.Errorf("Marshal(%T): %v, want the unsupported value type error", v, err)
		}
		if buf.Len() != 0 {
			t.Errorf("Marshal(%T) wrote %d bytes before failing", v, buf.Len())
		}
	}
}
