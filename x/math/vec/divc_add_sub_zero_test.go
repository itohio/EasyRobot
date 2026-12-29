package vec

import (
	"testing"

	"github.com/stretchr/testify/assert"

	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// DivCAdd(0) and DivCSub(0) mean what DivC(0) means, for every vec type: they panic, naming the method and the zero divisor.
func TestDivCAddAndDivCSubZeroPanicForEveryVecType(t *testing.T) {
	for name, pair := range map[string][2]vecTypes.Vector{
		"Vector":     {Vector{1, 2, 3}, Vector{4, 5, 6}},
		"Vector2D":   {Vector2D{1, 2}, Vector2D{4, 5}},
		"Vector3D":   {Vector3D{1, 2, 3}, Vector3D{4, 5, 6}},
		"Vector4D":   {Vector4D{1, 2, 3, 4}, Vector4D{4, 5, 6, 7}},
		"Quaternion": {Quaternion{1, 2, 3, 4}, Quaternion{4, 5, 6, 7}},
	} {
		v, v1 := pair[0], pair[1]
		assert.Equal(t, "vec."+name+".DivCAdd: divide by zero", panicOf(func() { v.DivCAdd(0, v1) }), name)
		assert.Equal(t, "vec."+name+".DivCSub: divide by zero", panicOf(func() { v.DivCSub(0, v1) }), name)
	}
}

// The slice Vector refuses the zero divisor before it touches anything: its receiver keeps its elements, and an empty slice refuses it too.
func TestSliceDivCAddAndDivCSubZeroLeaveTheReceiverAlone(t *testing.T) {
	v, v1 := Vector{1, 2, 3}, Vector{4, 5, 6}
	panicOf(func() { v.DivCAdd(0, v1) })
	panicOf(func() { v.DivCSub(0, v1) })
	assert.Equal(t, Vector{1, 2, 3}, v)
	assert.Equal(t, "vec.Vector.DivCAdd: divide by zero", panicOf(func() { Vector{}.DivCAdd(0, Vector{}) }))
	assert.Equal(t, "vec.Vector.DivCSub: divide by zero", panicOf(func() { Vector{}.DivCSub(0, Vector{}) }))
}

// A non-zero divisor still works in place, for the slice.
func TestSliceDivCAddAndDivCSubNonZero(t *testing.T) {
	v := Vector{1, 2, 3}
	assert.Equal(t, Vector{3, 6, 9}, v.DivCAdd(0.5, Vector{1, 2, 3}))
	assert.Equal(t, Vector{3, 6, 9}, v, "in place")
	assert.Equal(t, Vector{1, 2, 3}, v.DivCSub(0.5, Vector{1, 2, 3}))
}
