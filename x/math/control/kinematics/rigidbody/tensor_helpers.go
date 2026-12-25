package rigidbody

import (
	"github.com/itohio/EasyRobot/x/math/mat"
)

// InertiaSolidSphere returns the inertia matrix of a solid sphere of the given mass and radius about its centre:
// 0.4·m·r² on the diagonal.
func InertiaSolidSphere(mass, radius float32) mat.Matrix3x3 {
	value := 0.4 * mass * radius * radius
	return mat.Matrix3x3{{value, 0, 0}, {0, value, 0}, {0, 0, value}}
}

// InertiaSolidCylinder returns the inertia matrix of a solid cylinder about its centre with its axis along z: m·r²/2
// for z, and m/12·(3r²+h²) for x and y.
func InertiaSolidCylinder(mass, radius, height float32) mat.Matrix3x3 {
	iAxis := 0.5 * mass * radius * radius
	iRadial := (mass / 12) * (3*radius*radius + height*height)
	return mat.Matrix3x3{{iRadial, 0, 0}, {0, iRadial, 0}, {0, 0, iAxis}}
}

// InertiaBox returns the inertia matrix of a solid box of the given mass about its centre, with width along x, height
// along y and depth along z: for x, m/12·(h²+d²); for y, m/12·(w²+d²); for z, m/12·(w²+h²).
func InertiaBox(mass, width, height, depth float32) mat.Matrix3x3 {
	return mat.Matrix3x3{
		{(mass / 12) * (height*height + depth*depth), 0, 0},
		{0, (mass / 12) * (width*width + depth*depth), 0},
		{0, 0, (mass / 12) * (width*width + height*height)},
	}
}

// RotateInertia returns R·I·Rᵀ for the inertia I and the orientation matrix R, the inertia expressed in the rotated
// frame.
func RotateInertia(inertia mat.Matrix3x3, orientation mat.Matrix3x3) mat.Matrix3x3 {
	tmp := mat.Matrix3x3{}.Mul(orientation, inertia).(mat.Matrix3x3)
	orientationT := orientation.Transpose(orientation).(mat.Matrix3x3)
	return mat.Matrix3x3{}.Mul(tmp, orientationT).(mat.Matrix3x3)
}
