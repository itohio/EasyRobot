package vec

import (
	"testing"

	"github.com/stretchr/testify/assert"

	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Every concrete vec type reads a component by index through the narrow Indexer.
func TestAtReadsEveryComponentOfEveryVecType(t *testing.T) {
	for name, v := range map[string]interface {
		vecTypes.Indexer
		Len() int
	}{
		"Vector":     Vector{5, 6, 7},
		"Vector2D":   Vector2D{5, 6},
		"Vector3D":   Vector3D{5, 6, 7},
		"Vector4D":   Vector4D{5, 6, 7, 8},
		"Quaternion": Quaternion{5, 6, 7, 8},
	} {
		for i := 0; i < v.Len(); i++ {
			assert.Equal(t, float32(5+i), v.At(i), "%s.At(%d)", name, i)
		}
		for _, i := range []int{-1, v.Len()} {
			assert.NotEqual(t, "", panicOf(func() { v.At(i) }), "%s.At(%d) did not panic", name, i)
		}
	}
}
