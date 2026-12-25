package peg

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// TestExpressionDeclaredNameWins: an identifier in an expression that is the name of a field declared earlier in the
// pattern refers to that field, even when the name is also a type token (`c`, `f`, `s`, `u`, ...). Only an identifier that
// is not a declared name can be the type of a field the expression decodes.
func TestExpressionDeclaredNameWins(t *testing.T) {
	defer deadline(t)()
	for _, c := range []struct {
		pattern string
		want    map[string]Decision // packet bytes (as a string) -> decision
	}{
		// the name first in the expression, behind another operand, in a condition
		{"^%c:uu%(c>5)$", map[string]Decision{"\x0a\x00": DecisionEmit, "\x02\x00": DecisionDrop, "\x0a\x00\x03": DecisionDrop}},
		{"^%c:uu%(2*c>10)$", map[string]Decision{"\x0a\x00": DecisionEmit, "\x03\x00": DecisionDrop, "\x06\x00": DecisionEmit, "\x06\x00\x01": DecisionDrop}},
		{"^%f:uu%(10<f)$", map[string]Decision{"\x14\x00": DecisionEmit, "\x05\x00": DecisionDrop, "\x14\x00\x01": DecisionDrop}},
		{"^%s:u%(1+s==4)$", map[string]Decision{"\x03": DecisionEmit, "\x04": DecisionDrop, "\x03\x01": DecisionDrop}},
		{"^%c:u@(1<c)$", map[string]Decision{"\x05": DecisionEmit, "\x01": DecisionDrop, "\x00": DecisionDrop}},
		{"^%c:u@(c>1)$", map[string]Decision{"\x05": DecisionEmit, "\x01": DecisionDrop}},
		{"^%c:u%d:u%(c+d>5)$", map[string]Decision{"\x03\x04": DecisionEmit, "\x01\x01": DecisionDrop, "\x03\x04\x09": DecisionDrop}},
		// a name that is not declared is still the type of the field the expression decodes
		{"^%x:u%(x+c>5)$", map[string]Decision{"\x05\x01": DecisionEmit, "\x05": DecisionContinue}},
		// a declared name does not hide another type token in the expression
		{"^%c:u%(uu>1 && c>1)$", map[string]Decision{"\x05\x02\x00": DecisionEmit, "\x05\x00\x00": DecisionDrop}},
	} {
		prog := mustCompile(t, c.pattern)
		for packet, want := range c.want {
			state := NewDefaultState()
			state.AppendPacket([]byte(packet)...)
			got, err := prog.Decide(state)
			require.NoError(t, err, "%s on % x", c.pattern, packet)
			require.Equal(t, want, got, "%s on % x", c.pattern, packet)
		}
	}
}

// TestExpressionTypeTokenMustStandAlone: a type token followed by something that is not an operator, a parenthesis, a space or
// the end is not taken for the type of a field, so the error names what is wrong with the expression (the operator it does
// not know) instead of a misleading one: `uu%2` in a condition is "unexpected token %2", not "conditions cannot consume
// bytes".
func TestExpressionTypeTokenMustStandAlone(t *testing.T) {
	defer deadline(t)()
	for _, pattern := range []string{"^%uu@(uu%2)$", "^%uu@(uu.x)$", "^%uu@(uu,1)$"} {
		_, err := Compile(pattern)
		require.Error(t, err, pattern)
		require.NotContains(t, err.Error(), "cannot consume bytes", pattern)
		require.Contains(t, err.Error(), "unexpected token", pattern)
	}
}

// TestExpressionOwnNameIsTheType: a field's name is declared once the field is built, not before, so an expression that
// is named like the type it decodes still decodes it: `%u:(u*2)` is a field `u` holding twice a byte, as on main.
func TestExpressionOwnNameIsTheType(t *testing.T) {
	defer deadline(t)()
	prog := mustCompile(t, "^%u:(u*2)$")
	state := NewDefaultState()
	state.AppendPacket(0x15)
	got, err := prog.Decide(state)
	require.NoError(t, err)
	require.Equal(t, DecisionEmit, got)
	fields := state.Fields()
	require.Len(t, fields, 1)
	require.Equal(t, "u", fields[0].Name)
	require.EqualValues(t, 42, fields[0].Value)
}
