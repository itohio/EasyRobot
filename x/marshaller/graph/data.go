package graph

import (
	"encoding/binary"
	"fmt"
	"math"
	"reflect"

	"google.golang.org/protobuf/proto"
)

// DataType represents the type of data stored
type DataType uint8

const (
	// DataTypeProtobuf is the DataType 0, the zero value, for a proto.Message: the payload is its proto.Marshal bytes, and
	// the entry carries the message's type name so it can be decoded through the registry.
	DataTypeProtobuf DataType = iota
	// DataTypeBytes is the DataType 1 for a []byte: the payload is the bytes as they are. A nil value is stored as an
	// empty payload; any empty payload, of any type, reads back as nil.
	DataTypeBytes
	// DataTypeString is the DataType 2 for a string: the payload is its UTF-8 bytes.
	DataTypeString
	// DataTypeInt is the DataType 3 for an int: 8 bytes, little-endian, whatever the platform's int size.
	DataTypeInt
	// DataTypeInt8 is the DataType 4 for an int8: 1 byte.
	DataTypeInt8
	// DataTypeInt16 is the DataType 5 for an int16: 2 bytes, little-endian.
	DataTypeInt16
	// DataTypeInt32 is the DataType 6 for an int32: 4 bytes, little-endian.
	DataTypeInt32
	// DataTypeInt64 is the DataType 7 for an int64: 8 bytes, little-endian.
	DataTypeInt64
	// DataTypeUint is the DataType 8 for a uint: 8 bytes, little-endian, whatever the platform's uint size.
	DataTypeUint
	// DataTypeUint8 is the DataType 9 for a uint8: 1 byte.
	DataTypeUint8
	// DataTypeUint16 is the DataType 10 for a uint16: 2 bytes, little-endian.
	DataTypeUint16
	// DataTypeUint32 is the DataType 11 for a uint32: 4 bytes, little-endian.
	DataTypeUint32
	// DataTypeUint64 is the DataType 12 for a uint64: 8 bytes, little-endian.
	DataTypeUint64
	// DataTypeFloat32 is the DataType 13 for a float32: 4 bytes of its IEEE 754 bits, little-endian.
	DataTypeFloat32
	// DataTypeFloat64 is the DataType 14 for a float64: 8 bytes of its IEEE 754 bits, little-endian.
	DataTypeFloat64
	// DataTypeComplex64 is the DataType 15 for a complex64: 8 bytes, the real part then the imaginary part, each a
	// little-endian float32.
	DataTypeComplex64
	// DataTypeArray is the DataType 16 for a Go array: a 4-byte little-endian element count, then for each element its
	// DataType byte, a 2-byte type-name length and name, a 4-byte length (for string, slice and array elements only) and
	// the element's payload. It reads back as a []any.
	DataTypeArray
	// DataTypeSlice is the DataType 17 for a Go slice, in the same layout as DataTypeArray; an empty slice is an empty
	// payload, which reads back as nil. It otherwise reads back as a []any.
	DataTypeSlice
)

// serializeData serializes node or edge data to bytes.
// Supports: protobuf, bytes, strings, integers, floats, arrays, slices
// Returns payload bytes, data type, and optional protobuf type name.
func serializeData(data any) ([]byte, DataType, string, error) {
	if data == nil {
		return []byte{}, DataTypeBytes, "", nil
	}

	// Check for protobuf first
	if msg, ok := data.(proto.Message); ok {
		return serializeProtobuf(msg)
	}

	// Handle basic types
	if payload, dataType, ok := serializeScalar(data); ok {
		return payload, dataType, "", nil
	}

	// Handle arrays and slices
	rv := reflect.ValueOf(data)
	switch rv.Kind() {
	case reflect.Array, reflect.Slice:
		return serializeArrayOrSlice(rv)
	}

	// Default: treat as bytes
	if bytes, ok := data.([]byte); ok {
		return bytes, DataTypeBytes, "", nil
	}

	return nil, 0, "", fmt.Errorf("unsupported data type: %T", data)
}

// serializeProtobuf marshals msg and returns its bytes, DataTypeProtobuf and the message's full name (its Go type when
// the message has none).
func serializeProtobuf(msg proto.Message) ([]byte, DataType, string, error) {
	bytes, err := proto.Marshal(msg)
	if err != nil {
		return nil, 0, "", fmt.Errorf("failed to marshal protobuf: %w", err)
	}
	typeName := string(proto.MessageName(msg))
	if typeName == "" {
		typeName = reflect.TypeOf(msg).String()
	}
	return bytes, DataTypeProtobuf, typeName, nil
}

// serializeScalar encodes a []byte, string, integer, float or complex64 value; ok is false for any other type.
func serializeScalar(data any) (payload []byte, dataType DataType, ok bool) {
	switch v := data.(type) {
	case []byte:
		return v, DataTypeBytes, true
	case string:
		return []byte(v), DataTypeString, true
	}
	if payload, dataType, ok = serializeInteger(data); ok {
		return payload, dataType, true
	}
	return serializeFloat(data)
}

// serializeInteger encodes an int, uint or sized integer little-endian (int and uint as 8 bytes); ok is false for any
// other type.
func serializeInteger(data any) (payload []byte, dataType DataType, ok bool) {
	switch v := data.(type) {
	case int:
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], uint64(v))
		return append([]byte(nil), buf[:]...), DataTypeInt, true
	case int8:
		return []byte{byte(v)}, DataTypeInt8, true
	case int16:
		var buf [2]byte
		binary.LittleEndian.PutUint16(buf[:], uint16(v))
		return append([]byte(nil), buf[:]...), DataTypeInt16, true
	case int32:
		var buf [4]byte
		binary.LittleEndian.PutUint32(buf[:], uint32(v))
		return append([]byte(nil), buf[:]...), DataTypeInt32, true
	case int64:
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], uint64(v))
		return append([]byte(nil), buf[:]...), DataTypeInt64, true
	case uint:
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], uint64(v))
		return append([]byte(nil), buf[:]...), DataTypeUint, true
	case uint8:
		return []byte{v}, DataTypeUint8, true
	case uint16:
		var buf [2]byte
		binary.LittleEndian.PutUint16(buf[:], v)
		return append([]byte(nil), buf[:]...), DataTypeUint16, true
	case uint32:
		var buf [4]byte
		binary.LittleEndian.PutUint32(buf[:], v)
		return append([]byte(nil), buf[:]...), DataTypeUint32, true
	case uint64:
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], v)
		return append([]byte(nil), buf[:]...), DataTypeUint64, true
	}
	return nil, 0, false
}

// serializeFloat encodes a float32, float64 or complex64 (as two float32, real then imaginary) little-endian; ok is
// false for any other type.
func serializeFloat(data any) (payload []byte, dataType DataType, ok bool) {
	switch v := data.(type) {
	case float32:
		var buf [4]byte
		binary.LittleEndian.PutUint32(buf[:], math.Float32bits(v))
		return append([]byte(nil), buf[:]...), DataTypeFloat32, true
	case float64:
		var buf [8]byte
		binary.LittleEndian.PutUint64(buf[:], math.Float64bits(v))
		return append([]byte(nil), buf[:]...), DataTypeFloat64, true
	case complex64:
		// Store complex64 as two float32 values: real, imag
		var buf [8]byte
		realBits := math.Float32bits(real(v))
		imagBits := math.Float32bits(imag(v))
		binary.LittleEndian.PutUint32(buf[0:4], realBits)
		binary.LittleEndian.PutUint32(buf[4:8], imagBits)
		return append([]byte(nil), buf[:]...), DataTypeComplex64, true
	}
	return nil, 0, false
}

// serializeArrayOrSlice serializes arrays and slices
// Format: [4 bytes: length][for each element: 1 byte type][4 bytes: typeNameLen][typeName bytes][4 bytes: elemLen if needed][element bytes]
func serializeArrayOrSlice(rv reflect.Value) ([]byte, DataType, string, error) {
	length := rv.Len()
	if length == 0 {
		return []byte{}, DataTypeSlice, "", nil
	}

	// Get element type
	elemType := rv.Type().Elem()
	elemKind := elemType.Kind()

	// Serialize each element with type information
	var result []byte
	for i := 0; i < length; i++ {
		elem := rv.Index(i).Interface()
		elemBytes, elemDataType, elemTypeName, err := serializeData(elem)
		if err != nil {
			return nil, 0, "", fmt.Errorf("failed to serialize element %d: %w", i, err)
		}

		// Store element type (1 byte)
		result = append(result, byte(elemDataType))

		// Store type name length and type name (for protobuf and future extensibility)
		typeNameBytes := []byte(elemTypeName)
		typeNameLen := uint16(len(typeNameBytes))
		var lenBuf2 [2]byte
		binary.LittleEndian.PutUint16(lenBuf2[:], typeNameLen)
		result = append(result, lenBuf2[:]...)
		if typeNameLen > 0 {
			result = append(result, typeNameBytes...)
		}

		// Prepend element length for variable-length elements
		if needsLengthPrefix(elemKind) {
			var lenBuf4 [4]byte
			binary.LittleEndian.PutUint32(lenBuf4[:], uint32(len(elemBytes)))
			result = append(result, lenBuf4[:]...)
		}
		result = append(result, elemBytes...)
	}

	// Prepend array/slice length
	var lenBuf [4]byte
	binary.LittleEndian.PutUint32(lenBuf[:], uint32(length))
	result = append(lenBuf[:], result...)

	if rv.Kind() == reflect.Array {
		return result, DataTypeArray, "", nil
	}
	return result, DataTypeSlice, "", nil
}

// needsLengthPrefix returns true if the element type needs a length prefix
func needsLengthPrefix(kind reflect.Kind) bool {
	switch kind {
	case reflect.String, reflect.Slice, reflect.Array:
		return true
	default:
		return false
	}
}

// deserializeData deserializes bytes back to the original data type
func deserializeData(data []byte, dataType DataType, typeName string, registry map[string]proto.Message) (any, error) {
	if len(data) == 0 {
		return nil, nil
	}

	switch dataType {
	case DataTypeProtobuf:
		return deserializeProtobuf(data, typeName, registry)
	case DataTypeBytes:
		return data, nil
	case DataTypeString:
		return string(data), nil
	case DataTypeArray, DataTypeSlice:
		return deserializeArrayOrSlice(data, dataType, registry)
	default:
		return deserializeScalar(data, dataType)
	}
}

// deserializeProtobuf unmarshals data into a clone of the registered prototype named typeName.
func deserializeProtobuf(data []byte, typeName string, registry map[string]proto.Message) (any, error) {
	if typeName == "" {
		return nil, fmt.Errorf("missing protobuf type information")
	}
	if registry == nil {
		return nil, fmt.Errorf("protobuf type %q not registered", typeName)
	}
	prototype, ok := registry[typeName]
	if !ok || prototype == nil {
		return nil, fmt.Errorf("protobuf type %q not registered", typeName)
	}
	msg := proto.Clone(prototype)
	if err := proto.Unmarshal(data, msg); err != nil {
		return nil, fmt.Errorf("failed to unmarshal protobuf data: %w", err)
	}
	return msg, nil
}

// needBytes returns an error when data is shorter than n bytes for the named kind.
func needBytes(data []byte, n int, kind string) error {
	if len(data) >= n {
		return nil
	}
	// 1-byte kinds never get here: deserializeData returns early on empty data.
	return fmt.Errorf("insufficient data for %s: need %d bytes, got %d", kind, n, len(data))
}

// scalarSize is the encoded size and name of a fixed-size scalar data type.
func scalarSize(dataType DataType) (size int, kind string, ok bool) {
	switch dataType {
	case DataTypeInt8:
		return 1, "int8", true
	case DataTypeUint8:
		return 1, "uint8", true
	case DataTypeInt16:
		return 2, "int16", true
	case DataTypeUint16:
		return 2, "uint16", true
	case DataTypeInt32:
		return 4, "int32", true
	case DataTypeUint32:
		return 4, "uint32", true
	case DataTypeFloat32:
		return 4, "float32", true
	case DataTypeInt:
		return 8, "int", true
	case DataTypeInt64:
		return 8, "int64", true
	case DataTypeUint:
		return 8, "uint", true
	case DataTypeUint64:
		return 8, "uint64", true
	case DataTypeFloat64:
		return 8, "float64", true
	case DataTypeComplex64:
		return 8, "complex64", true
	}
	return 0, "", false
}

// deserializeScalar decodes a fixed-size little-endian integer, float or complex64 from the front of data.
func deserializeScalar(data []byte, dataType DataType) (any, error) {
	size, kind, ok := scalarSize(dataType)
	if !ok {
		return nil, fmt.Errorf("unknown data type: %d", dataType)
	}
	if err := needBytes(data, size, kind); err != nil {
		return nil, err
	}
	return decodeScalar(data, dataType), nil
}

// decodeScalar decodes data, already checked to hold scalarSize(dataType) bytes.
func decodeScalar(data []byte, dataType DataType) any {
	switch dataType {
	case DataTypeInt:
		return int(binary.LittleEndian.Uint64(data))
	case DataTypeInt8:
		return int8(data[0])
	case DataTypeInt16:
		return int16(binary.LittleEndian.Uint16(data))
	case DataTypeInt32:
		return int32(binary.LittleEndian.Uint32(data))
	case DataTypeInt64:
		return int64(binary.LittleEndian.Uint64(data))
	case DataTypeUint:
		return uint(binary.LittleEndian.Uint64(data))
	case DataTypeUint8:
		return data[0]
	case DataTypeUint16:
		return binary.LittleEndian.Uint16(data)
	case DataTypeUint32:
		return binary.LittleEndian.Uint32(data)
	case DataTypeUint64:
		return binary.LittleEndian.Uint64(data)
	case DataTypeFloat32:
		return math.Float32frombits(binary.LittleEndian.Uint32(data))
	case DataTypeFloat64:
		return math.Float64frombits(binary.LittleEndian.Uint64(data))
	default: // DataTypeComplex64
		return complex(math.Float32frombits(binary.LittleEndian.Uint32(data[0:4])), math.Float32frombits(binary.LittleEndian.Uint32(data[4:8])))
	}
}

// deserializeArrayOrSlice deserializes arrays and slices
// Format: [4 bytes: length][for each element: 1 byte type][2 bytes: typeNameLen][typeName bytes][4 bytes: elemLen if needed][element bytes]
func deserializeArrayOrSlice(data []byte, dataType DataType, registry map[string]proto.Message) (any, error) {
	if len(data) < 4 {
		return nil, fmt.Errorf("insufficient data for array/slice length")
	}
	length := int(binary.LittleEndian.Uint32(data[:4]))
	if length == 0 {
		return []any{}, nil
	}

	result := make([]any, 0, length)
	offset := 4
	for i := 0; i < length && offset < len(data); i++ {
		// Read element type
		if offset >= len(data) {
			return nil, fmt.Errorf("truncated data at element %d: missing type", i)
		}
		elemDataType := DataType(data[offset])
		offset++

		// Read type name length and type name
		if offset+2 > len(data) {
			return nil, fmt.Errorf("truncated data at element %d: missing type name length", i)
		}
		typeNameLen := int(binary.LittleEndian.Uint16(data[offset : offset+2]))
		offset += 2

		var elemTypeName string
		if typeNameLen > 0 {
			if offset+typeNameLen > len(data) {
				return nil, fmt.Errorf("truncated data at element %d: missing type name", i)
			}
			elemTypeName = string(data[offset : offset+typeNameLen])
			offset += typeNameLen
		}

		// Determine if element needs length prefix
		needsLenPrefix := elemDataType == DataTypeProtobuf || elemDataType == DataTypeBytes || elemDataType == DataTypeString || elemDataType == DataTypeArray || elemDataType == DataTypeSlice

		var elemLen int
		if needsLenPrefix {
			if offset+4 > len(data) {
				return nil, fmt.Errorf("truncated data at element %d: missing element length", i)
			}
			elemLen = int(binary.LittleEndian.Uint32(data[offset : offset+4]))
			offset += 4
		} else {
			// Fixed-size types
			elemLen = getFixedSize(elemDataType)
			if elemLen == 0 {
				return nil, fmt.Errorf("unknown fixed size for data type %d", elemDataType)
			}
		}

		// Read element bytes
		if offset+elemLen > len(data) {
			return nil, fmt.Errorf("truncated data at element %d: need %d bytes, have %d", i, elemLen, len(data)-offset)
		}
		elemBytes := data[offset : offset+elemLen]
		offset += elemLen

		// Deserialize element
		elem, err := deserializeData(elemBytes, elemDataType, elemTypeName, registry)
		if err != nil {
			return nil, fmt.Errorf("failed to deserialize element %d: %w", i, err)
		}
		result = append(result, elem)
	}

	return result, nil
}

// getFixedSize returns the fixed byte size for a data type, or 0 if variable-length
func getFixedSize(dataType DataType) int {
	switch dataType {
	case DataTypeInt8, DataTypeUint8:
		return 1
	case DataTypeInt16, DataTypeUint16:
		return 2
	case DataTypeInt32, DataTypeUint32, DataTypeFloat32:
		return 4
	case DataTypeInt64, DataTypeUint64, DataTypeInt, DataTypeUint, DataTypeFloat64, DataTypeComplex64:
		return 8
	default:
		return 0 // Variable-length
	}
}
