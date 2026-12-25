package peg

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/require"
)

// fakeRoot is a configurable root node that records its eval arguments.
type fakeRoot struct {
	status evalStatus
	end    int
	err    error
	mutate func(State)

	calls      int
	gotOffset  int
	gotPacket  []byte
	gotNonNilC bool
}

func (f *fakeRoot) eval(ctx *evalContext, data []byte, offset int, state State) (evalStatus, int, error) {
	f.calls++
	f.gotOffset = offset
	f.gotPacket = append([]byte{}, data...)
	f.gotNonNilC = ctx != nil
	if f.mutate != nil {
		f.mutate(state)
	}
	return f.status, f.end, f.err
}

func TestNewProgramCharacterisation(t *testing.T) {
	pk := []byte{1, 2, 3, 4}
	fld := func(name string, off int, ty FieldType, v interface{}) DecodedField {
		return DecodedField{Name: name, Offset: off, Type: ty, Value: v}
	}
	withFields := func(off int, fs ...DecodedField) func(State) {
		return func(s State) {
			for _, f := range fs {
				s.AddField(f)
			}
			s.SetOffset(off)
		}
	}
	cases := []struct {
		name      string
		root      *fakeRoot
		anchorEnd bool
		maxLen    int
		packet    []byte
		stateMax  int
		declared  int
		wantDec   Decision
	}{
		{name: "eval error drops", root: &fakeRoot{err: errors.New("x"), status: statusNeedMore}, packet: pk, wantDec: DecisionDrop},
		{name: "need more continues", root: &fakeRoot{status: statusNeedMore}, packet: pk, wantDec: DecisionContinue},
		{name: "need more over program maxLen drops", root: &fakeRoot{status: statusNeedMore}, maxLen: 3, packet: pk, wantDec: DecisionDrop},
		{name: "need more at program maxLen continues", root: &fakeRoot{status: statusNeedMore}, maxLen: 4, packet: pk, wantDec: DecisionContinue},
		{name: "need more over state maxLen drops", root: &fakeRoot{status: statusNeedMore}, stateMax: 3, packet: pk, wantDec: DecisionDrop},
		{name: "need more at state maxLen continues", root: &fakeRoot{status: statusNeedMore}, stateMax: 4, packet: pk, wantDec: DecisionContinue},
		{name: "need more ignores declared length", root: &fakeRoot{status: statusNeedMore}, declared: 2, packet: pk, wantDec: DecisionContinue},
		{name: "need more ignores anchorEnd", root: &fakeRoot{status: statusNeedMore}, anchorEnd: true, packet: pk, wantDec: DecisionContinue},
		{name: "ok emits", root: &fakeRoot{status: statusMatch, end: 4}, packet: pk, wantDec: DecisionEmit},
		{name: "ok over program maxLen drops", root: &fakeRoot{status: statusMatch}, maxLen: 3, packet: pk, wantDec: DecisionDrop},
		{name: "ok at program maxLen emits", root: &fakeRoot{status: statusMatch}, maxLen: 4, packet: pk, wantDec: DecisionEmit},
		{name: "ok over state maxLen drops", root: &fakeRoot{status: statusMatch}, stateMax: 3, packet: pk, wantDec: DecisionDrop},
		{name: "ok at state maxLen emits", root: &fakeRoot{status: statusMatch}, stateMax: 4, packet: pk, wantDec: DecisionEmit},
		{name: "declared longer than packet continues", root: &fakeRoot{status: statusMatch}, declared: 5, packet: pk, wantDec: DecisionContinue},
		{name: "declared shorter than packet drops", root: &fakeRoot{status: statusMatch}, declared: 3, packet: pk, wantDec: DecisionDrop},
		{name: "declared equal emits", root: &fakeRoot{status: statusMatch}, declared: 4, packet: pk, wantDec: DecisionEmit},
		{name: "declared mismatch beats anchorEnd", root: &fakeRoot{status: statusMatch, end: 4}, declared: 5, anchorEnd: true, packet: pk, wantDec: DecisionContinue},
		{name: "anchorEnd end==len emits", root: &fakeRoot{status: statusMatch, end: 4}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd offset==len emits", root: &fakeRoot{status: statusMatch, end: 1, mutate: func(s State) { s.SetOffset(4) }}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "no anchorEnd ignores unconsumed", root: &fakeRoot{status: statusMatch, end: 1}, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd no fields drops", root: &fakeRoot{status: statusMatch, end: 1}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd uint8 fields cover", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldUint8, uint8(1)), fld("b", 1, FieldInt8, int8(1)), fld("c", 2, FieldUint8, uint8(1)), fld("d", 3, FieldUint8, uint8(1)))},
			anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd uint8 fields short drops", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldUint8, uint8(1)), fld("c", 2, FieldUint8, uint8(1)))},
			anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd 16-bit", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 2, FieldUint16LE, uint16(1)))}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd 16-bit short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 1, FieldInt16BE, int16(1)))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd 32-bit", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldFloat32, float32(1)))}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd 32-bit short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldInt32LE, int32(1)))}, anchorEnd: true, packet: []byte{1, 2, 3, 4, 5}, wantDec: DecisionDrop},
		{name: "anchorEnd 64-bit", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldUint64BE, uint64(1)))}, anchorEnd: true, packet: []byte{1, 2, 3, 4, 5, 6, 7, 8}, wantDec: DecisionEmit},
		{name: "anchorEnd 64-bit short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldInt64LE, int64(1)))}, anchorEnd: true, packet: []byte{1, 2, 3, 4, 5, 6, 7, 8, 9}, wantDec: DecisionDrop},
		{name: "anchorEnd fixed string uses value length", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 1, FieldStringFixed, "abc"))}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd fixed string short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 1, FieldStringFixed, "ab"))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd fixed string non-string adds nothing", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 3, FieldStringFixed, 5))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd pascal adds 1+len", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldStringPascal, "abc"))}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd pascal short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldStringPascal, "ab"))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd cstring adds len+1", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldStringC, "abc"))}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd cstring short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldStringC, "ab"))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd cstring non-string adds nothing", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldStringC, 1))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd pascal non-string adds nothing", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldStringPascal, 1))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd varint counts as 1 byte", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 3, FieldVarintU, uint64(1)))}, anchorEnd: true, packet: pk, wantDec: DecisionEmit},
		{name: "anchorEnd varint short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 2, FieldVarintS, int64(1)))}, anchorEnd: true, packet: pk, wantDec: DecisionDrop},
		{name: "anchorEnd lone float64 consumes 8", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldFloat64, 1.0))}, anchorEnd: true, packet: make([]byte, 8), wantDec: DecisionEmit},
		{name: "anchorEnd lone float64 short", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldFloat64, 1.0))}, anchorEnd: true, packet: make([]byte, 9), wantDec: DecisionDrop},
		{name: "anchorEnd derived float64 skipped, base counted", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("base", 0, FieldUint8, uint8(1)), fld("expr", 0, FieldFloat64, 1.0))}, anchorEnd: true, packet: make([]byte, 2), wantDec: DecisionDrop},
		{name: "anchorEnd derived float64 skipped, base covers", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("base", 0, FieldUint8, uint8(1)), fld("expr", 0, FieldFloat64, 1.0))}, anchorEnd: true, packet: make([]byte, 1), wantDec: DecisionEmit},
		{name: "anchorEnd float64 same offset as non-float counts only that", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("base", 0, FieldUint8, uint8(1)), fld("expr", 0, FieldFloat64, 1.0), fld("x", 1, FieldUint8, uint8(1)))}, anchorEnd: true, packet: make([]byte, 2), wantDec: DecisionEmit},
		{name: "anchorEnd float64 at different offsets both count", root: &fakeRoot{status: statusMatch, end: 1, mutate: withFields(0,
			fld("a", 0, FieldFloat64, 1.0), fld("b", 1, FieldFloat64, 1.0))}, anchorEnd: true, packet: make([]byte, 9), wantDec: DecisionEmit},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			prog, err := newProgram("pat", tc.root, true, tc.anchorEnd, tc.maxLen)
			require.NoError(t, err)
			st := NewDefaultState()
			st.SetPacket(tc.packet)
			if tc.stateMax > 0 {
				st.SetMaxLength(tc.stateMax)
			}
			if tc.declared > 0 {
				st.SetDeclaredLength(tc.declared)
			}
			dec, err := prog.Decide(st)
			require.NoError(t, err)
			require.Equal(t, tc.wantDec, dec)
			require.Equal(t, tc.wantDec, st.Decision())
			require.Equal(t, 1, tc.root.calls)
			require.Equal(t, 0, tc.root.gotOffset)
			require.Equal(t, tc.packet, tc.root.gotPacket)
			require.True(t, tc.root.gotNonNilC)
		})
	}
}

func TestNewProgramFields(t *testing.T) {
	root := &fakeRoot{status: statusMatch}
	prog, err := newProgram("raw", root, true, false, 7)
	require.NoError(t, err)
	require.NotNil(t, prog.GenericExpressionGraph)
	require.Same(t, root, prog.root.(*fakeRoot))
	require.True(t, prog.anchorStart)
	require.False(t, prog.anchorEnd)
	require.Equal(t, 7, prog.maxLen)
	require.Equal(t, "raw", prog.rawPattern)
}

func TestNewProgramNilState(t *testing.T) {
	root := &fakeRoot{status: statusMatch}
	prog, err := newProgram("raw", root, false, false, 0)
	require.NoError(t, err)
	dec, err := prog.Decide(nil)
	require.NoError(t, err)
	require.Equal(t, DecisionEmit, dec)
	require.Equal(t, 1, root.calls)
	require.Empty(t, root.gotPacket)
}
