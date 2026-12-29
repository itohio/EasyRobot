package peg

import (
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// recState records every mutating call made on a state, in order.
type recState struct {
	*DefaultState
	log []string
}

func newRecState(packet []byte, offset int) *recState {
	s := &recState{DefaultState: NewDefaultState()}
	s.DefaultState.SetPacket(packet)
	s.DefaultState.SetOffset(offset)
	return s
}

func (s *recState) AddField(f DecodedField) {
	s.log = append(s.log, fmt.Sprintf("AddField(%s@%d,%d,%v)", f.Name, f.Offset, f.Type, f.Value))
	s.DefaultState.AddField(f)
}
func (s *recState) SetOffset(o int) {
	s.log = append(s.log, fmt.Sprintf("SetOffset(%d)", o))
	s.DefaultState.SetOffset(o)
}
func (s *recState) SetDecision(d Decision) {
	s.log = append(s.log, fmt.Sprintf("SetDecision(%v)", d))
	s.DefaultState.SetDecision(d)
}
func (s *recState) SetDeclaredLength(n int) {
	s.log = append(s.log, fmt.Sprintf("SetDeclaredLength(%d)", n))
	s.DefaultState.SetDeclaredLength(n)
}

func TestNewDecodeFieldOpCharacterisation(t *testing.T) {
	ten80 := append([]byte(strings.Repeat("\x80", 9)), 0x80)
	elevenBytesOK := append([]byte(strings.Repeat("\xff", 9)), 0x01)
	cases := []struct {
		name    string
		spec    FieldSpec
		packet  []byte
		offset  int
		dec     Decision
		done    bool
		log     []string
		offsetA int
	}{
		{"pascal ok", FieldSpec{Name: "p", Type: FieldStringPascal}, []byte{9, 3, 'a', 'b', 'c', 'z'}[1:], 0, DecisionContinue, true,
			[]string{"AddField(p@0,18,abc)", "SetOffset(4)", "SetDecision(0)"}, 4},
		{"pascal empty at offset", FieldSpec{Name: "p", Type: FieldStringPascal}, []byte{7, 0, 9}, 1, DecisionContinue, true,
			[]string{"AddField(p@1,18,)", "SetOffset(2)", "SetDecision(0)"}, 2},
		{"pascal offset at end", FieldSpec{Name: "p", Type: FieldStringPascal}, []byte{1}, 1, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 1},
		{"pascal short", FieldSpec{Name: "p", Type: FieldStringPascal}, []byte{3, 'a', 'b'}, 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"pascal exact", FieldSpec{Name: "p", Type: FieldStringPascal}, []byte{2, 'a', 'b'}, 0, DecisionContinue, true,
			[]string{"AddField(p@0,18,ab)", "SetOffset(3)", "SetDecision(0)"}, 3},

		{"cstr ok", FieldSpec{Name: "c", Type: FieldStringC}, []byte{'h', 'i', 0, 'x'}, 0, DecisionContinue, true,
			[]string{"AddField(c@0,19,hi)", "SetOffset(3)", "SetDecision(0)"}, 3},
		{"cstr empty", FieldSpec{Name: "c", Type: FieldStringC}, []byte{'q', 0}, 1, DecisionContinue, true,
			[]string{"AddField(c@1,19,)", "SetOffset(2)", "SetDecision(0)"}, 2},
		{"cstr unterminated", FieldSpec{Name: "c", Type: FieldStringC}, []byte{'h', 'i'}, 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"cstr offset at end", FieldSpec{Name: "c", Type: FieldStringC}, []byte{'h'}, 1, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 1},

		{"fixed zero size", FieldSpec{Name: "f", Type: FieldStringFixed, Size: 0}, []byte{1, 2}, 0, DecisionDrop, true,
			[]string{"SetDecision(1)"}, 0},
		{"fixed negative size", FieldSpec{Name: "f", Type: FieldStringFixed, Size: -1}, []byte{1, 2}, 0, DecisionDrop, true,
			[]string{"SetDecision(1)"}, 0},
		{"fixed short", FieldSpec{Name: "f", Type: FieldStringFixed, Size: 4}, []byte{'a', 'b', 'c'}, 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"fixed trims nul", FieldSpec{Name: "f", Type: FieldStringFixed, Size: 4}, []byte{'a', 'b', 0, 0, 'z'}, 0, DecisionContinue, true,
			[]string{"AddField(f@0,20,ab)", "SetOffset(4)", "SetDecision(0)"}, 4},
		{"fixed keeps inner nul", FieldSpec{Name: "f", Type: FieldStringFixed, Size: 3}, []byte{0, 'a', 0}, 0, DecisionContinue, true,
			[]string{"AddField(f@0,20,\x00a)", "SetOffset(3)", "SetDecision(0)"}, 3},

		{"varintU one byte", FieldSpec{Name: "v", Type: FieldVarintU}, []byte{0x05, 9}, 0, DecisionContinue, true,
			[]string{"AddField(v@0,16,5)", "SetOffset(1)", "SetDecision(0)"}, 1},
		{"varintU two bytes at offset", FieldSpec{Name: "v", Type: FieldVarintU}, []byte{9, 0xAC, 0x02}, 1, DecisionContinue, true,
			[]string{"AddField(v@1,16,300)", "SetOffset(3)", "SetDecision(0)"}, 3},
		{"varintU ten bytes", FieldSpec{Name: "v", Type: FieldVarintU}, elevenBytesOK, 0, DecisionContinue, true,
			[]string{"AddField(v@0,16,18446744073709551615)", "SetOffset(10)", "SetDecision(0)"}, 10},
		{"varintU truncated continuation", FieldSpec{Name: "v", Type: FieldVarintU}, []byte{0x80}, 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"varintU offset at end", FieldSpec{Name: "v", Type: FieldVarintU}, []byte{1}, 1, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 1},
		{"varintU offset past end", FieldSpec{Name: "v", Type: FieldVarintU}, []byte{1}, 5, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 5},
		{"varintU ten continuation bytes drop the packet", FieldSpec{Name: "v", Type: FieldVarintU}, ten80, 0, DecisionDrop, true,
			[]string{"SetDecision(1)"}, 0},
		{"varintU 12 continuation bytes drop the packet", FieldSpec{Name: "v", Type: FieldVarintU}, append(append([]byte{}, ten80...), 0x80, 0x80), 0, DecisionDrop, true,
			[]string{"SetDecision(1)"}, 0},
		{"varintU ten continuation bytes at an offset drop the packet", FieldSpec{Name: "v", Type: FieldVarintU}, append([]byte{7, 7}, ten80...), 2, DecisionDrop, true,
			[]string{"SetDecision(1)"}, 2},
		{"varintU nine continuation bytes wait for more", FieldSpec{Name: "v", Type: FieldVarintU}, ten80[:9], 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"varintU short window ends without continuation bit cannot fail", FieldSpec{Name: "v", Type: FieldVarintU}, []byte{0x01, 0x80}, 0, DecisionContinue, true,
			[]string{"AddField(v@0,16,1)", "SetOffset(1)", "SetDecision(0)"}, 1},

		{"varintS zigzag negative", FieldSpec{Name: "s", Type: FieldVarintS}, []byte{0x03}, 0, DecisionContinue, true,
			[]string{"AddField(s@0,17,-2)", "SetOffset(1)", "SetDecision(0)"}, 1},
		{"varintS zigzag positive two bytes", FieldSpec{Name: "s", Type: FieldVarintS}, []byte{0, 0xAC, 0x02}, 1, DecisionContinue, true,
			[]string{"AddField(s@1,17,150)", "SetOffset(3)", "SetDecision(0)"}, 3},
		{"varintS truncated", FieldSpec{Name: "s", Type: FieldVarintS}, []byte{0xff, 0xff}, 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"varintS empty", FieldSpec{Name: "s", Type: FieldVarintS}, nil, 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"varintS ten continuation bytes drop the packet", FieldSpec{Name: "s", Type: FieldVarintS}, ten80, 0, DecisionDrop, true,
			[]string{"SetDecision(1)"}, 0},
		{"varintS nine continuation bytes wait for more", FieldSpec{Name: "s", Type: FieldVarintS}, ten80[:9], 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},

		{"fixed-width u8", FieldSpec{Name: "a", Type: FieldUint8}, []byte{7}, 0, DecisionContinue, true,
			[]string{"AddField(a@0,0,7)", "SetOffset(1)", "SetDecision(0)"}, 1},
		{"fixed-width u16be at offset", FieldSpec{Name: "a", Type: FieldUint16BE}, []byte{0, 1, 2, 9}, 1, DecisionContinue, true,
			[]string{"AddField(a@1,3,258)", "SetOffset(3)", "SetDecision(0)"}, 3},
		{"fixed-width u32 short", FieldSpec{Name: "a", Type: FieldUint32LE}, []byte{1, 2, 3}, 0, DecisionContinue, false,
			[]string{"SetDecision(0)"}, 0},
		{"fixed-width f64 exact", FieldSpec{Name: "a", Type: FieldFloat64}, make([]byte, 8), 0, DecisionContinue, true,
			[]string{"AddField(a@0,15,0)", "SetOffset(8)", "SetDecision(0)"}, 8},
		{"unknown type zero size drops", FieldSpec{Name: "a", Type: FieldType(99)}, []byte{1, 2}, 0, DecisionDrop, true,
			[]string{"SetDecision(1)"}, 0},

		{"length u8", FieldSpec{Name: "n", Type: FieldUint8, Kind: FieldKindLength}, []byte{5}, 0, DecisionContinue, true,
			[]string{"AddField(n@0,0,5)", "SetDeclaredLength(5)", "SetOffset(1)", "SetDecision(0)"}, 1},
		{"length u16", FieldSpec{Name: "n", Type: FieldUint16LE, Kind: FieldKindLength}, []byte{0x10, 0x01}, 0, DecisionContinue, true,
			[]string{"AddField(n@0,2,272)", "SetDeclaredLength(272)", "SetOffset(2)", "SetDecision(0)"}, 2},
		{"length u32", FieldSpec{Name: "n", Type: FieldUint32BE, Kind: FieldKindLength}, []byte{0, 0, 0, 9}, 0, DecisionContinue, true,
			[]string{"AddField(n@0,7,9)", "SetDeclaredLength(9)", "SetOffset(4)", "SetDecision(0)"}, 4},
		{"length kind on signed type sets nothing", FieldSpec{Name: "n", Type: FieldInt8, Kind: FieldKindLength}, []byte{5}, 0, DecisionContinue, true,
			[]string{"AddField(n@0,1,5)", "SetOffset(1)", "SetDecision(0)"}, 1},
		{"length kind on u64 sets nothing", FieldSpec{Name: "n", Type: FieldUint64LE, Kind: FieldKindLength}, make([]byte, 8), 0, DecisionContinue, true,
			[]string{"AddField(n@0,10,0)", "SetOffset(8)", "SetDecision(0)"}, 8},
		{"normal kind u8 sets no declared length", FieldSpec{Name: "n", Type: FieldUint8}, []byte{5}, 0, DecisionContinue, true,
			[]string{"AddField(n@0,0,5)", "SetOffset(1)", "SetDecision(0)"}, 1},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			st := newRecState(tc.packet, tc.offset)
			dec, done := NewDecodeFieldOp(tc.spec)(st, nil)
			require.Equal(t, tc.dec, dec)
			require.Equal(t, tc.done, done)
			require.Equal(t, tc.log, st.log)
			require.Equal(t, tc.offsetA, st.Offset())
			require.Equal(t, tc.dec, st.Decision())
		})
	}
}

func TestNewDecodeFieldOpDeclaredLengthState(t *testing.T) {
	st := newRecState([]byte{200}, 0)
	st.DefaultState.SetMaxLength(50)
	_, _ = NewDecodeFieldOp(FieldSpec{Name: "n", Type: FieldUint8, Kind: FieldKindLength})(st, nil)
	require.Equal(t, 50, st.DeclaredLength())
	require.Len(t, st.Fields(), 1)
}
