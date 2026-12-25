// Twist kinematics: footholds, displacement, pose advance and angle wrapping.

package walk

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/control/kinematics/chain"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Foothold returns the touchdown point p* = n + ½·T_st·(v + ω×n) for neutral
// foot n (body frame) and body twist tw; z is kept.
func Foothold(n vec.Vector3D, tw Twist, stanceTime float32) vec.Vector3D {
	h := stanceTime / 2
	return vec.Vector3D{n[0] + h*(tw.VX-tw.W*n[1]), n[1] + h*(tw.VY+tw.W*n[0]), n[2]}
}

// displacement is the body motion over t at constant twist, in the body frame
// at the start: translation (dx, dy) and rotation θ (SE(2) exponential).
func displacement(tw Twist, t float32) (dx, dy, theta float32) {
	theta = tw.W * t
	if math32.Abs(theta) < 1e-6 {
		return tw.VX * t, tw.VY * t, theta
	}
	s := math32.Sin(theta) / tw.W
	half := math32.Sin(theta / 2)
	c := 2 * half * half / tw.W // (1 − cos θ)/ω
	return s*tw.VX - c*tw.VY, c*tw.VX + s*tw.VY, theta
}

// advance moves a level pose by twist tw for t seconds.
func advance(p chain.Pose, tw Twist, t float32) chain.Pose {
	dx, dy, theta := displacement(tw, t)
	c, s := math32.Cos(p.Yaw), math32.Sin(p.Yaw)
	p.X += c*dx - s*dy
	p.Y += s*dx + c*dy
	p.Yaw = wrapPi(p.Yaw + theta)
	return p
}

// wrapPi wraps any finite angle a to (−π, π].
func wrapPi(a float32) float32 {
	if a > -math32.Pi && a <= math32.Pi {
		return a
	}
	if a = math32.Remainder(a, 2*math32.Pi); a <= -math32.Pi {
		a += 2 * math32.Pi
	}
	return a
}

// afterMotion returns where a world-fixed point at body-frame p appears in the
// body frame after the body moved by tw for t.
func afterMotion(p vec.Vector3D, tw Twist, t float32) vec.Vector3D {
	dx, dy, theta := displacement(tw, t)
	c, s := math32.Cos(theta), math32.Sin(theta)
	x, y := p[0]-dx, p[1]-dy
	return vec.Vector3D{c*x + s*y, -s*x + c*y, p[2]}
}

// beforeMotion maps a point given in the body frame after the body moved by
// tw for t back to the body frame at the start (inverse of afterMotion).
func beforeMotion(p vec.Vector3D, tw Twist, t float32) vec.Vector3D {
	dx, dy, theta := displacement(tw, t)
	c, s := math32.Cos(theta), math32.Sin(theta)
	return vec.Vector3D{dx + c*p[0] - s*p[1], dy + s*p[0] + c*p[1], p[2]}
}
