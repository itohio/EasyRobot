package peg

import (
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
)

// TestMultipleUnboundedWildcards: a pattern with two or more unbounded '*' on one path is refused when compiled,
// with an error that names the second '*'. A single '*', counted wildcards (*N), skip-until (*?..?) and a '*' in each branch of
// a group of alternatives compile as before.
func TestMultipleUnboundedWildcards(t *testing.T) {
	refused := []struct {
		pattern string
		at      int // position of the second unbounded '*'
	}{
		{"^*%ll*$", 5},
		{"AA**", 3},
		{"AA*BB*CC", 5},
		{"AA***", 3},
		{"^AA*%ll*%(ll<50)*%cc$", 7},
		{"(AA*,BB)*", 8},
		{"AA(BB*,CC)*", 10},
		{"*(AA*)", 4},
	}
	for _, tc := range refused {
		_, err := Compile(tc.pattern)
		require.ErrorIs(t, err, ErrMultipleWildcards, tc.pattern)
		require.Contains(t, err.Error(), fmt.Sprintf("position %d", tc.at), tc.pattern)
		var target error = ErrMultipleWildcards
		require.True(t, errors.Is(err, target))
	}
	accepted := []string{
		"AA*",
		"^AA*%ll$",
		"AA*5BB*3",
		"AA*BB*3",
		"AA*5*",
		"AA*?BB?CC*",
		"(AA*,BB*)",
		"(AA*,BB*)CC",
		"^AA%*u",
		"AA*%uu*5",
	}
	for _, pattern := range accepted {
		_, err := Compile(pattern)
		require.NoError(t, err, pattern)
	}
	require.False(t, strings.Contains(ErrMultipleWildcards.Error(), "position"))
}

// A single '*' still matches as before.
func TestSingleUnboundedWildcardStillMatches(t *testing.T) {
	prog := mustCompile(t, "^AA*%u$")
	state := NewDefaultState()
	state.AppendPacket(0xAA, 0x01, 0x42)
	decision, err := prog.Decide(state)
	require.NoError(t, err)
	require.Equal(t, DecisionEmit, decision)
	require.Equal(t, uint8(0x42), state.Fields()[0].Value)
}
