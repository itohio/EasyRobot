// Rotation and orientation matrices and the identity.

package mat

import (
	"github.com/chewxy/math32"
	matTypes "github.com/itohio/EasyRobot/x/math/mat/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

// Rotation2D writes the 2x2 counter-clockwise rotation by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 2x2.
func (m Matrix) Rotation2D(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 2, 2,
		c, -s,
		s, c,
	)
}

// RotationX writes the 3x3 rotation about the X axis by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 3x3.
func (m Matrix) RotationX(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		1, 0, 0,
		0, c, -s,
		0, s, c,
	)
}

// RotationY writes the 3x3 rotation about the Y axis by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 3x3.
func (m Matrix) RotationY(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		c, 0, s,
		0, 1, 0,
		-s, 0, c,
	)
}

// RotationZ writes the 3x3 rotation about the Z axis by a radians into the top-left block and returns the receiver; other elements are left unchanged. It panics if the receiver is smaller than 3x3.
func (m Matrix) RotationZ(a float32) matTypes.Matrix {
	c := math32.Cos(a)
	s := math32.Sin(a)
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		c, -s, 0,
		s, c, 0,
		0, 0, 1,
	)
}

// Orientation writes a 3x3 rotation into the top-left block and returns the receiver; other elements are left unchanged. q must be a vec.Quaternion (else it panics) read as axis-angle: elements 0-2 are the axis and Theta() (element 3) is the angle in radians; the axis is not normalised here.
func (m Matrix) Orientation(q vecTypes.Quaternion) matTypes.Matrix {
	qVal := q.(vec.Quaternion)
	theta := qVal.Theta() / 2

	qr := math32.Cos(theta)
	s := math32.Sin(theta)
	qi := qVal[0] * s
	qj := qVal[1] * s
	qk := qVal[2] * s

	qjqj := qj * qj
	qiqi := qi * qi
	qkqk := qk * qk
	qiqj := qi * qj
	qjqr := qj * qr
	qiqk := qi * qk
	qiqr := qi * qr
	qkqr := qk * qr
	qjqk := qj * qk
	return m.SetSubmatrixRaw(0, 0, 3, 3,
		1.0-2.0*(qjqj+qkqk),
		2.0*(qiqj+qkqr),
		2.0*(qiqk+qjqr),
		2.0*(qiqj+qkqr),
		1.0-2.0*(qiqi+qkqk),
		2.0*(qjqk+qiqr),
		2.0*(qiqk+qjqr),
		2.0*(qjqk+qiqr),
		1.0-2.0*(qiqi+qjqj),
	)
}

// Eye zeroes every element, then sets m[i][i] to 1 for each row i, and returns the receiver. It panics if a row is shorter than its index.
func (m Matrix) Eye() matTypes.Matrix {
	for i := range m {
		row := m[i][:]
		for j := range row {
			row[j] = 0
		}
	}
	for i := range m {
		m[i][i] = 1
	}
	return m
}
