// Small rotation and vector helpers: matrix, mul, step, rotate, finite, abs, turn, lean and unit.

package strapdown

// matrix is the rotation matrix of the unit quaternion q (row-major).
func matrix(q [4]float32) [9]float32 {
	w, x, y, z := q[0], q[1], q[2], q[3]
	return [9]float32{
		1 - 2*(y*y+z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
		2 * (x*y + w*z), 1 - 2*(x*x+z*z), 2 * (y*z - w*x),
		2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2*(x*x+y*y),
	}
}

// mul is the 3×3 matrix m (row-major) times v.
func mul(m [9]float32, v [3]float32) [3]float32 {
	return [3]float32{
		m[0]*v[0] + m[1]*v[1] + m[2]*v[2],
		m[3]*v[0] + m[4]*v[1] + m[5]*v[2],
		m[6]*v[0] + m[7]*v[1] + m[8]*v[2],
	}
}

// step integrates one sample of world acceleration r less bias b
// (trapezoid, as for the motion itself).
func (s *shadow) step(r, b [3]float32, dt float32) {
	for i := range 3 {
		a := r[i] - b[i]
		v := s.V[i] + (s.A[i]+a)*dt/2
		s.P[i] += (s.V[i] + v) * dt / 2
		s.V[i], s.A[i] = v, a
	}
}

// rotate returns v rotated by the unit quaternion q = [w, x, y, z]:
// v' = v + w·t + u × t with t = 2·(u × v), u = (x, y, z).
func rotate(q [4]float32, v [3]float32) [3]float32 {
	w, x, y, z := q[0], q[1], q[2], q[3]
	tx, ty, tz := 2*(y*v[2]-z*v[1]), 2*(z*v[0]-x*v[2]), 2*(x*v[1]-y*v[0])
	return [3]float32{
		v[0] + w*tx + y*tz - z*ty,
		v[1] + w*ty + z*tx - x*tz,
		v[2] + w*tz + x*ty - y*tx,
	}
}

// finite reports whether x is neither NaN nor ±Inf (a sum of values is
// finite only if every value is, barring overflow to Inf, which is also
// rejected).
func finite(x float32) bool { return x-x == 0 }

func abs(x float32) float32 { return max(x, -x) }

// turn is q advanced by the body-frame rate w over dt (first order, then
// brought back to unit length by one Newton step: no square root).
func turn(q [4]float32, w [3]float32, dt float32) [4]float32 {
	hx, hy, hz := w[0]*dt/2, w[1]*dt/2, w[2]*dt/2
	return unit([4]float32{
		q[0] - q[1]*hx - q[2]*hy - q[3]*hz,
		q[1] + q[0]*hx + q[2]*hz - q[3]*hy,
		q[2] + q[0]*hy - q[1]*hz + q[3]*hx,
		q[3] + q[0]*hz + q[1]*hy - q[2]*hx,
	})
}

// lean is q turned by the small world-frame rotation vector d.
func lean(q [4]float32, d [3]float32) [4]float32 {
	hx, hy, hz := d[0]/2, d[1]/2, d[2]/2
	return unit([4]float32{
		q[0] - hx*q[1] - hy*q[2] - hz*q[3],
		q[1] + hx*q[0] + hy*q[3] - hz*q[2],
		q[2] - hx*q[3] + hy*q[0] + hz*q[1],
		q[3] + hx*q[2] - hy*q[1] + hz*q[0],
	})
}

// unit brings a nearly unit quaternion back to unit length.
func unit(q [4]float32) [4]float32 {
	s := (3 - (q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3])) / 2
	return [4]float32{q[0] * s, q[1] * s, q[2] * s, q[3] * s}
}
