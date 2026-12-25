package dh

import (
	"testing"

	"github.com/stretchr/testify/require"
)

// kintypes.Constraints says a DenavitHartenberg chain declares its constraints: the joint limits are the lower and
// upper bounds of the state, one row per joint.
func TestConstraintSetDeclaresTheJointLimits(t *testing.T) {
	k := newChain(t, 1e-5, 10,
		Config{Min: -1, Max: 2, R: 1, Index: 0},
		Config{Min: 0, Max: 0.5, D: 1, Index: 3},
		Config{Min: -3, Max: 3, Alpha: 0.1, Index: 1},
	)
	c := k.ConstraintSet()
	require.NotNil(t, c.StateLower)
	require.NotNil(t, c.StateUpper)
	require.Equal(t, 3, c.StateLower.Rows())
	require.Equal(t, 1, c.StateLower.Cols())
	require.Equal(t, 3, c.StateUpper.Rows())
	require.Equal(t, 1, c.StateUpper.Cols())
	for i, want := range [][2]float32{{-1, 2}, {0, 0.5}, {-3, 3}} {
		require.Equal(t, want[0], column(c.StateLower)[i][0], "lower of joint %d", i)
		require.Equal(t, want[1], column(c.StateUpper)[i][0], "upper of joint %d", i)
	}
	require.Nil(t, c.StateRate)
	require.Nil(t, c.ControlLower)
	require.Nil(t, c.ControlUpper)
	require.Nil(t, c.ControlRate)
	require.Nil(t, c.Coupling)
}
