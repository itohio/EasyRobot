package mat

import (
	"fmt"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
	"github.com/stretchr/testify/require"
)

// The slice Matrix.Orientation reads its quaternion through the interface it was given, as the fixed-size matrices do, so a
// *vec.Quaternion, a quaternion type of the caller's and a slice-backed 4-vector give the matrix the vec.Quaternion value gives.
func TestSliceOrientationTakesEveryFormOfAQuaternion(t *testing.T) {
	defer deadline(t)()
	for _, q := range []vec.Quaternion{{0.1, 0.2, 0.3, 0.9}, {0, 0, 1, 1.2}, {0.6, 0, 0.8, -0.7}, {0, 0, 0, 0}} {
		q := q
		want := New(3, 3).Orientation(q)
		for _, form := range []struct {
			name string
			q    vecTypes.Quaternion
		}{
			{"*vec.Quaternion", &q},
			{"a quaternion type of the caller's", userQuat{q}},
			{"vec.Vector of 4", vec.Vector{q[0], q[1], q[2], q[3]}},
		} {
			t.Run(fmt.Sprintf("%v/%s", q, form.name), func(t *testing.T) {
				var got any
				p := panicOf(func() { got = New(3, 3).Orientation(form.q) })
				require.Nil(t, p, "panicked: %v", p)
				require.Equal(t, want, got)
			})
		}
	}
}

// What is not a quaternion is refused with a panic that names the method and the type it was given.
func TestSliceOrientationRefusesWhatIsNotAQuaternion(t *testing.T) {
	defer deadline(t)()
	for _, bad := range []vecTypes.Quaternion{vec.Vector3D{1, 2, 3}, vec.Vector{1, 2, 3}, vec.Vector{1, 2, 3, 4, 5}, nil} {
		t.Run(fmt.Sprintf("%T", bad), func(t *testing.T) {
			p := panicOf(func() { New(3, 3).Orientation(bad) })
			require.NotNil(t, p, "did not panic")
			require.Contains(t, panicText(p), "Matrix.Orientation: expected a quaternion of 4 components")
			if bad != nil {
				require.Contains(t, panicText(p), fmt.Sprintf("%T", bad))
			}
		})
	}
}
