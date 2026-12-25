package peg

import "testing"

// BenchmarkDecodeFieldOp times the op NewDecodeFieldOp returns, which runs once per decoded field of every packet,
// for each kind of field it decodes. The state is reused: its offset and fields are reset on each call.
func BenchmarkDecodeFieldOp(b *testing.B) {
	cases := []struct {
		name   string
		spec   FieldSpec
		packet []byte
	}{
		{"uint8", FieldSpec{Name: "a", Type: FieldUint8}, []byte{7, 1, 2, 3}},
		{"int16BE", FieldSpec{Name: "a", Type: FieldInt16BE}, []byte{0x12, 0x34, 1, 2}},
		{"uint32LE", FieldSpec{Name: "a", Type: FieldUint32LE}, []byte{1, 2, 3, 4, 5}},
		{"uint64BE", FieldSpec{Name: "a", Type: FieldUint64BE}, []byte{1, 2, 3, 4, 5, 6, 7, 8, 9}},
		{"float32", FieldSpec{Name: "a", Type: FieldFloat32}, []byte{0, 0, 0x80, 0x3f, 1}},
		{"float64", FieldSpec{Name: "a", Type: FieldFloat64}, []byte{0, 0, 0, 0, 0, 0, 0xf0, 0x3f, 1}},
		{"lengthU16LE", FieldSpec{Name: "n", Type: FieldUint16LE, Kind: FieldKindLength}, []byte{9, 0, 1, 2}},
		{"pascal", FieldSpec{Name: "s", Type: FieldStringPascal}, []byte{5, 'h', 'e', 'l', 'l', 'o', 1}},
		{"cstring", FieldSpec{Name: "s", Type: FieldStringC}, []byte{'h', 'e', 'l', 'l', 'o', 0, 1}},
		{"fixedString8", FieldSpec{Name: "s", Type: FieldStringFixed, Size: 8}, []byte{'h', 'i', 0, 0, 0, 0, 0, 0, 1}},
		{"varintU3", FieldSpec{Name: "v", Type: FieldVarintU}, []byte{0xac, 0x82, 0x01, 9}},
		{"varintS2", FieldSpec{Name: "v", Type: FieldVarintS}, []byte{0xe5, 0x03, 9}},
	}
	for _, c := range cases {
		b.Run(c.name, func(b *testing.B) {
			op := NewDecodeFieldOp(c.spec)
			st := NewDefaultState()
			st.SetPacket(c.packet)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				st.SetOffset(0)
				st.ResetFields()
				op(st, nil)
			}
		})
	}
}
