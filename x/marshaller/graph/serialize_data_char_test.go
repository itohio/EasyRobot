package graph

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"
	"google.golang.org/protobuf/types/known/wrapperspb"
)

type notSerialisable struct{ A int }

func TestSerializeDataCharacterisation(t *testing.T) {
	pm, err := proto.Marshal(wrapperspb.String("hi"))
	require.NoError(t, err)

	cases := []struct {
		name     string
		in       any
		payload  []byte
		dt       DataType
		typeName string
	}{
		{"nil", nil, []byte{}, DataTypeBytes, ""},
		{"protobuf message", wrapperspb.String("hi"), pm, DataTypeProtobuf, "google.protobuf.StringValue"},
		{"bytes", []byte{1, 2, 3}, []byte{1, 2, 3}, DataTypeBytes, ""},
		{"string", "abc", []byte("abc"), DataTypeString, ""},
		{"int", int(-1), le64(math.MaxUint64), DataTypeInt, ""},
		{"int8", int8(-1), []byte{0xff}, DataTypeInt8, ""},
		{"int16", int16(-2), []byte{0xfe, 0xff}, DataTypeInt16, ""},
		{"int32", int32(-3), le32(0xfffffffd), DataTypeInt32, ""},
		{"int64", int64(5), le64(5), DataTypeInt64, ""},
		{"uint", uint(6), le64(6), DataTypeUint, ""},
		{"uint8", uint8(200), []byte{200}, DataTypeUint8, ""},
		{"uint16", uint16(0x0201), []byte{1, 2}, DataTypeUint16, ""},
		{"uint32", uint32(0x01020304), []byte{4, 3, 2, 1}, DataTypeUint32, ""},
		{"uint64", uint64(1 << 40), le64(1 << 40), DataTypeUint64, ""},
		{"float32", float32(1.5), le32(math.Float32bits(1.5)), DataTypeFloat32, ""},
		{"float64", float64(-2.25), le64(math.Float64bits(-2.25)), DataTypeFloat64, ""},
		{"complex64", complex64(complex(1, -2)), append(le32(math.Float32bits(1)), le32(math.Float32bits(-2))...), DataTypeComplex64, ""},
		{"empty slice", []int{}, []byte{}, DataTypeSlice, ""},
		{"slice of int8", []int8{1, -1}, []byte{2, 0, 0, 0, byte(DataTypeInt8), 0, 0, 1, byte(DataTypeInt8), 0, 0, 0xff}, DataTypeSlice, ""},
		{"array of uint8", [2]uint8{7, 8}, []byte{2, 0, 0, 0, byte(DataTypeUint8), 0, 0, 7, byte(DataTypeUint8), 0, 0, 8}, DataTypeArray, ""},
		{"slice of strings has a length prefix per element", []string{"a", "bc"},
			[]byte{2, 0, 0, 0, byte(DataTypeString), 0, 0, 1, 0, 0, 0, 'a', byte(DataTypeString), 0, 0, 2, 0, 0, 0, 'b', 'c'}, DataTypeSlice, ""},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			payload, dt, typeName, err := serializeData(c.in)
			require.NoError(t, err)
			assert.Equal(t, c.payload, payload)
			assert.Equal(t, c.dt, dt)
			assert.Equal(t, c.typeName, typeName)
		})
	}
}

func TestSerializeDataErrors(t *testing.T) {
	_, _, _, err := serializeData(notSerialisable{1})
	require.Error(t, err)
	assert.Equal(t, "unsupported data type: graph.notSerialisable", err.Error())

	_, _, _, err = serializeData([]notSerialisable{{1}})
	require.Error(t, err)
	assert.Equal(t, "failed to serialize element 0: unsupported data type: graph.notSerialisable", err.Error())

	// a nil pointer to a protobuf message marshals to an empty message
	var nilMsg *wrapperspb.StringValue
	payload, dt, typeName, err := serializeData(nilMsg)
	require.NoError(t, err)
	assert.Empty(t, payload)
	assert.Equal(t, DataTypeProtobuf, dt)
	assert.Equal(t, "google.protobuf.StringValue", typeName)
}
