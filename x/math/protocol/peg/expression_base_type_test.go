package peg

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// TestExpressionFieldAnywhere: the field an expression decodes is named by the type token in it, wherever it stands: on the
// left or the right of a comparison, first or second in `&&`, inside parentheses. Before, only the first identifier of the
// expression was looked at, so `50<uu && uu<1500` decoded no field, the packet was not consumed and the decision was Drop.
func TestExpressionFieldAnywhere(t *testing.T) {
	defer deadline(t)()
	le := func(v uint16) []byte { return []byte{byte(v), byte(v >> 8)} }
	for _, c := range []struct {
		pattern string
		in      map[uint16]Decision // the uu value of a 2-byte packet and the decision wanted
	}{
		{"^%(uu>50 && uu<1500)$", map[uint16]Decision{100: DecisionEmit, 10: DecisionDrop, 50: DecisionDrop, 51: DecisionEmit, 1499: DecisionEmit, 1500: DecisionDrop}},
		{"^%(50<uu && uu<1500)$", map[uint16]Decision{100: DecisionEmit, 10: DecisionDrop, 50: DecisionDrop, 51: DecisionEmit, 1499: DecisionEmit, 1500: DecisionDrop}},
		{"^%(uu>50 && 1500>uu)$", map[uint16]Decision{100: DecisionEmit, 10: DecisionDrop, 50: DecisionDrop, 51: DecisionEmit, 1499: DecisionEmit, 1500: DecisionDrop}},
		{"^%(50<uu && 1500>uu)$", map[uint16]Decision{100: DecisionEmit, 10: DecisionDrop, 50: DecisionDrop, 51: DecisionEmit, 1499: DecisionEmit, 1500: DecisionDrop}},
		{"^%((50<uu) && (uu<1500))$", map[uint16]Decision{100: DecisionEmit, 10: DecisionDrop, 1500: DecisionDrop}},
		{"^%(50<uu)$", map[uint16]Decision{100: DecisionEmit, 50: DecisionDrop, 10: DecisionDrop}},
		{"^%(1500>uu)$", map[uint16]Decision{100: DecisionEmit, 1499: DecisionEmit, 1500: DecisionDrop, 2000: DecisionDrop}},
		{"^%(10 + uu == 110)$", map[uint16]Decision{100: DecisionEmit, 99: DecisionDrop}},
		{"^%(110 == 10 + uu)$", map[uint16]Decision{100: DecisionEmit, 99: DecisionDrop}},
	} {
		prog := mustCompile(t, c.pattern)
		for v, want := range c.in {
			state := NewDefaultState()
			state.AppendPacket(le(v)...)
			got, err := prog.Decide(state)
			require.NoError(t, err, "%s on %d", c.pattern, v)
			require.Equal(t, want, got, "%s on %d", c.pattern, v)
		}
	}
}

// TestExpressionFieldAnywhereValue: the decoded value is the one the expression sees, whichever side the field is on.
func TestExpressionFieldAnywhereValue(t *testing.T) {
	defer deadline(t)()
	for _, pattern := range []string{"^%out:(uu*2)$", "^%out:(2*uu)$", "^%out:(1+uu+1-2+uu)$"} {
		prog := mustCompile(t, pattern)
		state := NewDefaultState()
		state.AppendPacket(0x15, 0x00) // 21
		got, err := prog.Decide(state)
		require.NoError(t, err, pattern)
		require.Equal(t, DecisionEmit, got, pattern)
		fields := state.Fields()
		require.Len(t, fields, 1, pattern)
		require.EqualValues(t, 42, fields[0].Value, pattern)
	}
}

// TestExpressionWithoutField: an expression that holds no type token decodes nothing and consumes no byte.
func TestExpressionWithoutField(t *testing.T) {
	defer deadline(t)()
	prog := mustCompile(t, "^AA%(1<2)$")
	state := NewDefaultState()
	state.AppendPacket(0xAA)
	got, err := prog.Decide(state)
	require.NoError(t, err)
	require.Equal(t, DecisionEmit, got)
}
