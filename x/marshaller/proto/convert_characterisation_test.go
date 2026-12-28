package marshallerv1

import (
	"fmt"
	"testing"

	pb "github.com/itohio/EasyRobot/types/core"
	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

func testFactory(d tensor.DataType, s types.Shape) tensor.Tensor { return tensor.New(d, s) }

// TestProtoToTensorCharacterisation pins protoToTensor: every source dtype
// into its own type and into a converted type, the payload-field mismatch
// (data left zero), odd complex payloads, and the invalid-proto error.
func TestProtoToTensorCharacterisation(t *testing.T) {
	cases := []struct {
		name string
		pt   *pb.Tensor
		dest tensor.DataType
		dt   tensor.DataType
		want string // "<shape> <data>"
	}{
		{"fp32 same", &pb.Tensor{Dtype: "fp32", Shape: []int32{2, 2}, DataF32: []float32{1, 2, 3, 4}}, 0, types.FP32, "[2 2] [1 2 3 4]"},
		{"fp32 explicit same", &pb.Tensor{Dtype: "fp32", Shape: []int32{3}, DataF32: []float32{1.5, 2.5, 3.5}}, types.FP32, types.FP32, "[3] [1.5 2.5 3.5]"},
		{"fp32 to fp64", &pb.Tensor{Dtype: "fp32", Shape: []int32{2}, DataF32: []float32{0.5, 2}}, types.FP64, types.FP64, "[2] [0.5 2]"},
		{"fp32 payload longer than tensor", &pb.Tensor{Dtype: "fp32", Shape: []int32{2}, DataF32: []float32{1, 2, 3}}, 0, types.FP32, "[2] [1 2]"},
		{"fp32 no payload", &pb.Tensor{Dtype: "fp32", Shape: []int32{2}}, 0, types.FP32, "[2] [0 0]"},
		{"fp64 same", &pb.Tensor{Dtype: "fp64", Shape: []int32{2}, DataF64: []float64{1e10, -2}}, 0, types.FP64, "[2] [1e+10 -2]"},
		{"fp64 to fp32", &pb.Tensor{Dtype: "fp64", Shape: []int32{2}, DataF64: []float64{0.25, 8}}, types.FP32, types.FP32, "[2] [0.25 8]"},
		{"fp64 wrong field", &pb.Tensor{Dtype: "fp64", Shape: []int32{2}, DataF32: []float32{1, 2}}, 0, types.FP64, "[2] [0 0]"},
		{"int32 same", &pb.Tensor{Dtype: "int32", Shape: []int32{3}, DataI32: []int32{-1, 0, 7}}, 0, types.INT32, "[3] [-1 0 7]"},
		{"int32 to fp32", &pb.Tensor{Dtype: "int32", Shape: []int32{2}, DataI32: []int32{-1, 7}}, types.FP32, types.FP32, "[2] [-1 7]"},
		{"int64 same", &pb.Tensor{Dtype: "int64", Shape: []int32{2}, DataI64: []int64{1 << 40, -3}}, 0, types.INT64, "[2] [1099511627776 -3]"},
		{"int64 to fp64", &pb.Tensor{Dtype: "int64", Shape: []int32{2}, DataI64: []int64{9, -3}}, types.FP64, types.FP64, "[2] [9 -3]"},
		{"int same", &pb.Tensor{Dtype: "int", Shape: []int32{3}, DataI64: []int64{4, 5, -6}}, 0, types.INT, "[3] [4 5 -6]"},
		{"int to fp32", &pb.Tensor{Dtype: "int", Shape: []int32{2}, DataI64: []int64{4, -6}}, types.FP32, types.FP32, "[2] [4 -6]"},
		{"c64 same", &pb.Tensor{Dtype: "c64", Shape: []int32{2}, DataF32: []float32{1, 2, 3, 4}}, 0, types.C64, "[2] [(1+2i) (3+4i)]"},
		{"c64 explicit same", &pb.Tensor{Dtype: "c64", Shape: []int32{2}, DataF32: []float32{1, 2, 3, 4}}, types.C64, types.C64, "[2] [(1+2i) (3+4i)]"},
		{"c64 to fp32 keeps real parts", &pb.Tensor{Dtype: "c64", Shape: []int32{2}, DataF32: []float32{1, 2, 3, 4}}, types.FP32, types.FP32, "[2] [1 3]"},
		{"c64 odd payload ignored", &pb.Tensor{Dtype: "c64", Shape: []int32{2}, DataF32: []float32{1, 2, 3}}, 0, types.C64, "[2] [(0+0i) (0+0i)]"},
		{"c64 payload longer than tensor", &pb.Tensor{Dtype: "c64", Shape: []int32{1}, DataF32: []float32{1, 2, 3, 4}}, 0, types.C64, "[1] [(1+2i)]"},
		{"unknown dtype uses the destination", &pb.Tensor{Dtype: "bogus", Shape: []int32{2}, DataF32: []float32{1, 2}}, types.FP32, types.FP32, "[2] [0 0]"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := protoToTensor(tc.pt, tc.dest, testFactory)
			if err != nil {
				t.Fatal(err)
			}
			if got.DataType() != tc.dt {
				t.Errorf("dtype = %d, want %d", got.DataType(), tc.dt)
			}
			s := fmt.Sprintf("%v %v", []int(got.Shape()), got.Data())
			if s != tc.want {
				t.Errorf("got  %s\nwant %s", s, tc.want)
			}
		})
	}
}

func TestProtoToTensorInvalidCharacterisation(t *testing.T) {
	for name, pt := range map[string]*pb.Tensor{"nil": nil, "no shape": {Dtype: "fp32", DataF32: []float32{1}}} {
		t.Run(name, func(t *testing.T) {
			got, err := protoToTensor(pt, 0, testFactory)
			if err == nil || err.Error() != "invalid tensor proto" || got != nil {
				t.Errorf("got (%v, %v), want (nil, invalid tensor proto)", got, err)
			}
		})
	}
}

// Every destination type converts element by element through SetAt: a fraction is cut toward zero, a value outside an
// integer type's range is clamped, and a complex destination gets a zero imaginary part.
func TestProtoToTensorConvertsToEveryDestination(t *testing.T) {
	pt := &pb.Tensor{Dtype: "fp32", Shape: []int32{3}, DataF32: []float32{1.9, -2.9, 300}}
	for _, c := range []struct {
		dest tensor.DataType
		want string
	}{
		{types.INT32, "[1 -2 300]"},
		{types.INT64, "[1 -2 300]"},
		{types.INT, "[1 -2 300]"},
		{types.UINT8, "[1 0 255]"},
		{types.C64, "[(1.9+0i) (-2.9+0i) (300+0i)]"},
	} {
		got, err := protoToTensor(pt, c.dest, testFactory)
		if err != nil || fmt.Sprint(got.Data()) != c.want {
			t.Errorf("to %v: %v, %v; want %s", c.dest, got, err, c.want)
		}
	}
}
