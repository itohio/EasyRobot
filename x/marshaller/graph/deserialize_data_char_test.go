package graph

import (
	"encoding/binary"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/wrapperspb"
)

func le64(v uint64) []byte { b := make([]byte, 8); binary.LittleEndian.PutUint64(b, v); return b }
func le32(v uint32) []byte { b := make([]byte, 4); binary.LittleEndian.PutUint32(b, v); return b }

func TestDeserializeDataCharacterisation(t *testing.T) {
	pm, err := proto.Marshal(wrapperspb.String("hi"))
	require.NoError(t, err)
	reg := map[string]proto.Message{"google.protobuf.StringValue": wrapperspb.String("")}

	ok := []struct {
		name string
		dt   DataType
		data []byte
		want any
	}{
		{"bytes", DataTypeBytes, []byte{1, 2}, []byte{1, 2}},
		{"string", DataTypeString, []byte("abc"), "abc"},
		{"int", DataTypeInt, le64(uint64(math.MaxUint64)), -1},
		{"int8", DataTypeInt8, []byte{0xff, 7}, int8(-1)},
		{"int16", DataTypeInt16, []byte{0xfe, 0xff, 9}, int16(-2)},
		{"int32", DataTypeInt32, le32(0xfffffffd), int32(-3)},
		{"int64", DataTypeInt64, le64(5), int64(5)},
		{"uint", DataTypeUint, le64(6), uint(6)},
		{"uint8", DataTypeUint8, []byte{200}, uint8(200)},
		{"uint16", DataTypeUint16, []byte{1, 2}, uint16(0x0201)},
		{"uint32", DataTypeUint32, le32(0x01020304), uint32(0x01020304)},
		{"uint64", DataTypeUint64, le64(1 << 40), uint64(1 << 40)},
		{"float32", DataTypeFloat32, le32(math.Float32bits(1.5)), float32(1.5)},
		{"float64", DataTypeFloat64, le64(math.Float64bits(-2.25)), float64(-2.25)},
		{"complex64", DataTypeComplex64, append(le32(math.Float32bits(1)), le32(math.Float32bits(-2))...), complex64(complex(1, -2))},
		{"longer payload is read from the front", DataTypeUint16, []byte{1, 0, 9, 9}, uint16(1)},
	}
	for _, tc := range ok {
		t.Run(tc.name, func(t *testing.T) {
			got, err := deserializeData(tc.data, tc.dt, "", nil)
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}

	short := []struct {
		dt   DataType
		data []byte
		want string
	}{
		{DataTypeInt, make([]byte, 7), "insufficient data for int: need 8 bytes, got 7"},
		{DataTypeInt16, []byte{1}, "insufficient data for int16: need 2 bytes, got 1"},
		{DataTypeInt32, []byte{1, 2, 3}, "insufficient data for int32: need 4 bytes, got 3"},
		{DataTypeInt64, make([]byte, 4), "insufficient data for int64: need 8 bytes, got 4"},
		{DataTypeUint, make([]byte, 1), "insufficient data for uint: need 8 bytes, got 1"},
		{DataTypeUint16, []byte{1}, "insufficient data for uint16: need 2 bytes, got 1"},
		{DataTypeUint32, []byte{1}, "insufficient data for uint32: need 4 bytes, got 1"},
		{DataTypeUint64, []byte{1}, "insufficient data for uint64: need 8 bytes, got 1"},
		{DataTypeFloat32, []byte{1}, "insufficient data for float32: need 4 bytes, got 1"},
		{DataTypeFloat64, []byte{1}, "insufficient data for float64: need 8 bytes, got 1"},
		{DataTypeComplex64, make([]byte, 7), "insufficient data for complex64: need 8 bytes, got 7"},
	}
	for _, tc := range short {
		t.Run(tc.want, func(t *testing.T) {
			_, err := deserializeData(tc.data, tc.dt, "", nil)
			require.EqualError(t, err, tc.want)
		})
	}
	// one-byte kinds can only be short when empty, and empty is nil, nil
	for _, dt := range []DataType{DataTypeInt8, DataTypeUint8, DataTypeProtobuf, DataTypeBytes, DataTypeString, DataTypeInt, DataTypeSlice, DataType(99)} {
		got, err := deserializeData(nil, dt, "x", reg)
		assert.Nil(t, got)
		assert.NoError(t, err, "empty payload of type %d", dt)
	}

	t.Run("protobuf", func(t *testing.T) {
		got, err := deserializeData(pm, DataTypeProtobuf, "google.protobuf.StringValue", reg)
		require.NoError(t, err)
		assert.Equal(t, "hi", got.(*wrapperspb.StringValue).Value)
		assert.Equal(t, "", reg["google.protobuf.StringValue"].(*wrapperspb.StringValue).Value, "the registered prototype is cloned, not filled")
	})
	errs := []struct {
		name     string
		typeName string
		reg      map[string]proto.Message
		data     []byte
		want     string
	}{
		{"no type name", "", reg, pm, "missing protobuf type information"},
		{"nil registry", "t", nil, pm, `protobuf type "t" not registered`},
		{"unknown type", "t", reg, pm, `protobuf type "t" not registered`},
		{"nil prototype", "n", map[string]proto.Message{"n": nil}, pm, `protobuf type "n" not registered`},
		{"bad bytes", "google.protobuf.StringValue", reg, []byte{0xff, 0xff}, "failed to unmarshal protobuf data: "},
	}
	for _, tc := range errs {
		t.Run(tc.name, func(t *testing.T) {
			_, err := deserializeData(tc.data, DataTypeProtobuf, tc.typeName, tc.reg)
			require.Error(t, err)
			assert.True(t, strings.HasPrefix(err.Error(), tc.want), err.Error())
		})
	}
	_, err = deserializeData([]byte{1}, DataType(99), "", nil)
	assert.EqualError(t, err, "unknown data type: 99")

	t.Run("array and slice go to the element decoder", func(t *testing.T) {
		payload, dt, tn, err := serializeData([]int16{1, -2, 3})
		require.NoError(t, err)
		require.Contains(t, []DataType{DataTypeArray, DataTypeSlice}, dt)
		got, err := deserializeData(payload, dt, tn, nil)
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprint([]int16{1, -2, 3}), fmt.Sprint(got))
	})
}
