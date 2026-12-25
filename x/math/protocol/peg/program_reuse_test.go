package peg

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// TestProgramReuse: a compiled Program is shared by every packet decoded with it, so one Decide must not change what the
// next one sees. Before, a wildcard's count was written into the AST node during evaluation: `*2` turned into `*` after
// its first success, and a `*` that was waiting for bytes kept the count it had asked for.
func TestProgramReuse(t *testing.T) {
	defer deadline(t)()

	t.Run("explicit wildcard count survives", func(t *testing.T) {
		prog := mustCompile(t, "^AA*2BB")
		for i := 0; i < 3; i++ {
			state := NewDefaultState()
			state.AppendPacket(0xAA, 0x01, 0x02, 0xBB, 0xCC)
			decision, err := prog.Decide(state)
			require.NoError(t, err)
			require.Equal(t, DecisionEmit, decision, "call %d", i)
		}
	})

	t.Run("length driven packet fed byte by byte, twice", func(t *testing.T) {
		prog := mustCompile(t, "^55AA*ll$")
		for i := 0; i < 2; i++ {
			state := NewDefaultState()
			var last Decision
			for _, b := range []byte{0x55, 0xAA, 0x01, 0x05, 0x00} {
				state.AppendPacket(b)
				var err error
				last, err = prog.Decide(state)
				require.NoError(t, err)
			}
			require.Equal(t, DecisionEmit, last, "packet %d", i)
			require.Equal(t, 5, state.DeclaredLength(), "packet %d", i)
		}
	})
}
