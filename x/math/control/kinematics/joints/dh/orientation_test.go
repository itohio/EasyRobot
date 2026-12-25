package dh

import (
	"math"
	"testing"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/mat"
)

// rotationOf is the rotation matrix of the unit quaternion (x, y, z, w): Hamilton, active, R(q) v = q v q*.
func rotationOf(x, y, z, w float64) [3][3]float64 {
	return [3][3]float64{
		{1 - 2*(y*y+z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)},
		{2 * (x*y + w*z), 1 - 2*(x*x+z*z), 2 * (y*z - w*x)},
		{2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2*(x*x+y*y)},
	}
}

func matMul(a, b [3][3]float64) (c [3][3]float64) {
	for i := range 3 {
		for j := range 3 {
			for k := range 3 {
				c[i][j] += a[i][k] * b[k][j]
			}
		}
	}
	return c
}

func rotZ(a float64) [3][3]float64 {
	return [3][3]float64{{math.Cos(a), -math.Sin(a), 0}, {math.Sin(a), math.Cos(a), 0}, {0, 0, 1}}
}

func rotX(a float64) [3][3]float64 {
	return [3][3]float64{{1, 0, 0}, {0, math.Cos(a), -math.Sin(a)}, {0, math.Sin(a), math.Cos(a)}}
}

// Forward writes the effector orientation as the quaternion (x, y, z, w) of the rotation part of H0n: a joint turning
// about +z by θ gives (0, 0, sin θ/2, cos θ/2), not its inverse.
func TestForwardOrientationIsTheEffectorRotation(t *testing.T) {
	defer deadline(t)()
	k := newChain(t, 1e-5, 10, Config{Min: -math32.Pi, Max: math32.Pi, R: 1, Index: 0})
	for _, th := range []float32{0.6, -0.6, 2.5} {
		st := mat.New(1, 1)
		st[0][0] = th
		dst := mat.New(effectorSize, 1)
		if err := k.Forward(st, dst, nil); err != nil {
			t.Fatal(err)
		}
		half := float64(th) / 2
		want := [4]float64{0, 0, math.Sin(half), math.Cos(half)}
		for i, w := range want {
			if d := math.Abs(float64(dst[3+i][0]) - w); d > 1e-6 {
				t.Errorf("θ=%g: quaternion = %v, want %v", th, dst.Flat()[3:7], want)
				break
			}
		}
	}
}

// An articulated arm (standard DH: α = (π/2, 0, 0), a = (0, a2, a3), d = (d1, 0, 0)) has R = Rz(θ1)·Rx(π/2)·Rz(θ2+θ3).
func TestForwardOrientationOfAnArticulatedArm(t *testing.T) {
	defer deadline(t)()
	row := func(alpha, r, d float32) Config {
		return Config{Min: -math32.Pi, Max: math32.Pi, Alpha: alpha, R: r, D: d, Index: 0}
	}
	k := newChain(t, 1e-5, 10, row(math32.Pi/2, 0, 0.3), row(0, 0.5, 0), row(0, 0.4, 0))
	for _, q := range [][3]float64{{0.4, -0.7, 1.1}, {-2.0, 0.3, -0.9}, {2.9, 1.4, 0.2}} {
		st := mat.New(3, 1)
		st[0][0], st[1][0], st[2][0] = float32(q[0]), float32(q[1]), float32(q[2])
		dst := mat.New(effectorSize, 1)
		if err := k.Forward(st, dst, nil); err != nil {
			t.Fatal(err)
		}
		want := matMul(rotZ(q[0]), matMul(rotX(math.Pi/2), rotZ(q[1]+q[2])))
		got := rotationOf(float64(dst[3][0]), float64(dst[4][0]), float64(dst[5][0]), float64(dst[6][0]))
		for i := range 3 {
			for j := range 3 {
				if d := math.Abs(got[i][j] - want[i][j]); d > 1e-5 {
					t.Fatalf("q=%v: R[%d][%d] = %g, want %g (quaternion %v)", q, i, j, got[i][j], want[i][j], dst.Flat()[3:7])
				}
			}
		}
	}
}
