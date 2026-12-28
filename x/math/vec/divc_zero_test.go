package vec

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// DivC(0) means one thing for every vec type: it panics, naming the method and the zero divisor.
func TestDivCZeroPanicsForEveryVecType(t *testing.T) {
	for name, v := range map[string]vecTypes.Vector{
		"Vector":     Vector{1, 2, 3},
		"Vector2D":   Vector2D{1, 2},
		"Vector3D":   Vector3D{1, 2, 3},
		"Vector4D":   Vector4D{1, 2, 3, 4},
		"Quaternion": Quaternion{1, 2, 3, 4},
	} {
		assert.Equal(t, "vec."+name+".DivC: divide by zero", panicOf(func() { v.DivC(0) }), name)
	}
}

// The panic is on the zero divisor, not on the length: an empty slice still refuses it, and still divides by any other c.
func TestSliceDivCEmptyAndNonZero(t *testing.T) {
	assert.Equal(t, "vec.Vector.DivC: divide by zero", panicOf(func() { Vector{}.DivC(0) }))
	assert.Equal(t, Vector{}, Vector{}.DivC(2))
	v := Vector{2, 4, -6}
	assert.Equal(t, Vector{1, 2, -3}, v.DivC(2))
	assert.Equal(t, Vector{1, 2, -3}, v, "slice DivC works in place")
}

// Normal of the slice Vector guards a zero length itself (its doc: "A zero vector is left unchanged"): no panic.
func TestSliceNormalOfZeroVectorIsLeftUnchanged(t *testing.T) {
	z := Vector{0, 0, 0}
	var got vecTypes.Vector
	require.Equal(t, "", panicOf(func() { got = z.Normal() }), "Vector.Normal of a zero vector panicked")
	assert.Equal(t, Vector{0, 0, 0}, got)
	assert.Equal(t, Vector{0, 0, 0}, z)
	assert.Equal(t, Vector{0.6, 0.8}, Vector{3, 4}.Normal())
}
