package planar

import (
	"errors"
	"math"
	"math/rand"
	"testing"

	"github.com/chewxy/math32"
	kintypes "github.com/itohio/EasyRobot/x/math/control/kinematics/types"
	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/stretchr/testify/require"
)

// The 2-DOF arm yaws about +z by a0 and pitches by a1 (positive up) about a pivot l0 out from the yaw axis; the tip is l1
// from the pivot: p = Rz(a0) (l0 + l1 cos a1, 0, l1 sin a1). With limits wider than a turn every reachable p has an exact
// solution, including p behind the yaw axis (l0 + l1 cos a1 < 0), where the yaw is a0 = atan2(y, x) + pi.
func TestPlanar2DOF_InverseReproducesForwardOverTheWholeRange(t *testing.T) {
	defer deadline(t)()
	wide := Config{Min: -math32.Pi, Max: math32.Pi}
	k := newP2(t, [2]Config{{Min: wide.Min, Max: wide.Max, Length: 0.1}, {Min: wide.Min, Max: wide.Max, Length: 0.5}})
	r := rand.New(rand.NewSource(11))
	for range 400 {
		a0, a1 := float32((r.Float64()*2-1)*3), float32((r.Float64()*2-1)*3)
		state := mat.New(2, 1)
		state[0][0], state[1][0] = a0, a1
		want := mat.New(planarEffectorSize, 1)
		require.NoError(t, k.Forward(state, want, nil))

		controls := mat.New(2, 1)
		require.NoError(t, k.Backward(nil, want, controls), "a0=%g a1=%g target %v", a0, a1, want.Flat()[:3])
		got := mat.New(planarEffectorSize, 1)
		require.NoError(t, k.Forward(controls, got, nil))
		for i := range 3 {
			if d := math.Abs(float64(got[i][0] - want[i][0])); d > 1e-4 {
				t.Fatalf("a0=%g a1=%g: FK(IK(p)) = %v, p = %v", a0, a1, got.Flat()[:3], want.Flat()[:3])
			}
		}
	}
}

// A target that is not on the arm's reachable surface (|(rho - l0, z)| != l1) is outside the workspace: ErrUnreachable, with
// the best effort in controls, the arm aimed at the target.
func TestPlanar2DOF_TargetOffTheSurfaceIsUnreachable(t *testing.T) {
	defer deadline(t)()
	wide := [2]Config{{Min: -math32.Pi, Max: math32.Pi, Length: 0.1}, {Min: -math32.Pi, Max: math32.Pi, Length: 0.5}}
	k := newP2(t, wide)
	for _, target := range [][3]float32{{5, 0, 0}, {0.1, 0, 0}, {0, 0.3, 0.1}} {
		dest := mat.New(planarEffectorSize, 1)
		dest[0][0], dest[1][0], dest[2][0] = target[0], target[1], target[2]
		controls := mat.New(2, 1)
		err := k.Backward(nil, dest, controls)
		if !errors.Is(err, kintypes.ErrUnreachable) {
			t.Fatalf("target %v: err = %v, want ErrUnreachable", target, err)
		}
		rho := math32.Sqrt(target[0]*target[0] + target[1]*target[1])
		if d := math32.Abs(controls[0][0] - math32.Atan2(target[1], target[0])); d > 1e-6 {
			t.Errorf("target %v: yaw = %g, want aimed at the target %g", target, controls[0][0], math32.Atan2(target[1], target[0]))
		}
		if d := math32.Abs(controls[1][0] - math32.Atan2(target[2], rho-0.1)); d > 1e-6 {
			t.Errorf("target %v: pitch = %g, want aimed at the target %g", target, controls[1][0], math32.Atan2(target[2], rho-0.1))
		}
	}
}

// A target on the surface that needs a joint past its limit is ErrJointLimit, with the in-limit best effort in controls.
func TestPlanar2DOF_TargetBeyondALimitIsAJointLimitError(t *testing.T) {
	defer deadline(t)()
	k := newP2(t, [2]Config{{Min: -math32.Pi / 2, Max: math32.Pi / 2, Length: 1}, {Min: -math32.Pi / 4, Max: math32.Pi / 4, Length: 1}})
	state := mat.New(2, 1)
	state[0][0], state[1][0] = 0.3, math32.Pi/4 // inside the limits
	dest := mat.New(planarEffectorSize, 1)
	require.NoError(t, k.Forward(state, dest, nil))
	dest[2][0] = 1 // pitch 90 degrees, past the pitch limit: (rho - l0, z) = (0, 1) is on the surface
	dest[0][0], dest[1][0] = math32.Cos(0.3), math32.Sin(0.3)
	controls := mat.New(2, 1)
	err := k.Backward(nil, dest, controls)
	if !errors.Is(err, kintypes.ErrJointLimit) {
		t.Fatalf("err = %v, want ErrJointLimit", err)
	}
	if controls[0][0] < -math32.Pi/2 || controls[0][0] > math32.Pi/2 || controls[1][0] < -math32.Pi/4-1e-6 || controls[1][0] > math32.Pi/4+1e-6 {
		t.Errorf("controls %v outside the limits", controls.Flat())
	}
}
