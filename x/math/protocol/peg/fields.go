package peg

// FieldType is the wire type of a decoded field; it fixes the width, byte order and Go type of DecodedField.Value,
// which the Field* constants list.
type FieldType int

const (
	// FieldUint8 is an unsigned byte; the decoded value is a uint8.
	FieldUint8 FieldType = iota
	// FieldInt8 is a signed byte; the decoded value is an int8.
	FieldInt8
	// FieldUint16LE is a little-endian unsigned 16-bit integer; the decoded value is a uint16.
	FieldUint16LE
	// FieldUint16BE is a big-endian unsigned 16-bit integer; the decoded value is a uint16.
	FieldUint16BE
	// FieldInt16LE is a little-endian signed 16-bit integer; the decoded value is an int16.
	FieldInt16LE
	// FieldInt16BE is a big-endian signed 16-bit integer; the decoded value is an int16.
	FieldInt16BE
	// FieldUint32LE is a little-endian unsigned 32-bit integer; the decoded value is a uint32.
	FieldUint32LE
	// FieldUint32BE is a big-endian unsigned 32-bit integer; the decoded value is a uint32.
	FieldUint32BE
	// FieldInt32LE is a little-endian signed 32-bit integer; the decoded value is an int32.
	FieldInt32LE
	// FieldInt32BE is a big-endian signed 32-bit integer; the decoded value is an int32.
	FieldInt32BE
	// FieldUint64LE is a little-endian unsigned 64-bit integer; the decoded value is a uint64.
	FieldUint64LE
	// FieldUint64BE is a big-endian unsigned 64-bit integer; the decoded value is a uint64.
	FieldUint64BE
	// FieldInt64LE is a little-endian signed 64-bit integer; the decoded value is an int64.
	FieldInt64LE
	// FieldInt64BE is a big-endian signed 64-bit integer; the decoded value is an int64.
	FieldInt64BE
	// FieldFloat32 is an IEEE 754 single, always read little-endian (there is no big-endian float type); the decoded value
	// is a float32.
	FieldFloat32
	// FieldFloat64 is an IEEE 754 double, always read little-endian (there is no big-endian float type); the decoded value
	// is a float64.
	FieldFloat64
	// FieldVarintU is a protobuf-style unsigned varint of 1 to 10 bytes; the decoded value is a uint64.
	FieldVarintU
	// FieldVarintS is a protobuf-style zigzag signed varint of 1 to 10 bytes; the decoded value is an int64.
	FieldVarintS
	// FieldStringPascal is a string with a one-byte length prefix (at most 255 bytes); the decoded value is a string
	// without the prefix.
	FieldStringPascal
	// FieldStringC is a NUL-terminated string; the decoded value is a string without the terminator, and the NUL is
	// consumed.
	FieldStringC
	// FieldStringFixed is a string of exactly FieldSpec.Size bytes; the decoded value is a string with trailing NUL bytes
	// trimmed. A Size of 0 or less drops the packet.
	FieldStringFixed
)

// FieldKind says what a decoded field means to the packet: an ordinary value (FieldKindNormal) or its declared length
// (FieldKindLength).
type FieldKind int

const (
	// FieldKindNormal is the zero FieldKind: the field is an ordinary value.
	FieldKindNormal FieldKind = iota
	// FieldKindLength marks a field whose value is the packet's declared length: when it decodes to a uint8 or uint16 (a
	// uint32 too, through NewDecodeFieldOp) it calls State.SetDeclaredLength.
	FieldKindLength
)

// FieldSpec describes one field to decode: its Name, wire Type and Kind, and Size, the byte length of a
// FieldStringFixed. Count is declared but nothing in this package reads it.
type FieldSpec struct {
	Name  string
	Type  FieldType
	Kind  FieldKind
	Count int
	Size  int // used for fixed strings
}

// TotalBytes returns the fixed encoded size of the field in bytes: 1, 2, 4 or 8 for the numeric types and Size for
// FieldStringFixed (0 if Size is not positive). It returns 0 for the varint, Pascal and C string types, whose size
// depends on the data, and for an unknown Type.
func (f FieldSpec) TotalBytes() int {
	switch f.Type {
	case FieldUint8:
		return 1
	case FieldInt8:
		return 1
	case FieldUint16LE, FieldUint16BE, FieldInt16LE, FieldInt16BE:
		return 2
	case FieldUint32LE, FieldUint32BE, FieldInt32LE, FieldInt32BE, FieldFloat32:
		return 4
	case FieldUint64LE, FieldUint64BE, FieldInt64LE, FieldInt64BE, FieldFloat64:
		return 8
	case FieldVarintU, FieldVarintS:
		return 0 // Variable length (1-10 bytes), caller must handle
	case FieldStringFixed:
		if f.Size <= 0 {
			return 0
		}
		return f.Size
	default:
		return 0
	}
}
