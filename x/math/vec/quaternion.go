package vec

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

var _ vecTypes.Vector = Quaternion{}

// Quaternion is a quaternion stored by value as (x, y, z, w); element 3 is the scalar part. All methods use value receivers, so they operate on a copy and the result must be taken from the return value.
type Quaternion [4]float32

// Release is a no-op; the array is stored by value.
func (v Quaternion) Release() {}

// Len returns 4.
func (v Quaternion) Len() int {
	return 4
}

// At returns component i (0 is x, 3 is w); it panics if i is out of range. It implements types.Indexer.
func (v Quaternion) At(i int) float32 { return v[i] }

// View returns a Vector slice over the receiver's own copy of the array; it does not alias the caller's value.
func (v Quaternion) View() vecTypes.Vector {
	return Vector(v[:])
}

// Slice returns a Vector slice [start:end] of the receiver's copy, so writes through it do not affect the caller's value. A negative end means 4. It panics if the range is out of bounds.
func (v Quaternion) Slice(start, end int) vecTypes.Vector {
	if end < 0 {
		end = len(v)
	}
	return Vector(v[start:end])
}

// XY returns the x and y components (elements 0 and 1).
func (v Quaternion) XY() (float32, float32) {
	return v[0], v[1]
}

// XYZ returns the x, y and z components (elements 0 to 2).
func (v Quaternion) XYZ() (float32, float32, float32) {
	return v[0], v[1], v[2]
}

// XYZW returns the x, y, z and w components (elements 0 to 3).
func (v Quaternion) XYZW() (float32, float32, float32, float32) {
	return v[0], v[1], v[2], v[3]
}

// SumSqr returns the sum of squares of the four components.
func (v Quaternion) SumSqr() float32 {
	return v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]
}

// Magnitude returns the Euclidean length, sqrt(SumSqr).
func (v Quaternion) Magnitude() float32 {
	return math32.Sqrt(v.SumSqr())
}

// DistanceSqr returns the squared Euclidean distance to v1, which must be a Quaternion (else it panics).
func (v Quaternion) DistanceSqr(v1 vecTypes.Vector) float32 {
	other := v1.(Quaternion)
	d0 := v[0] - other[0]
	d1 := v[1] - other[1]
	d2 := v[2] - other[2]
	d3 := v[3] - other[3]
	return d0*d0 + d1*d1 + d2*d2 + d3*d3
}

// Distance returns the Euclidean distance to v1, sqrt(DistanceSqr).
func (v Quaternion) Distance(v1 vecTypes.Vector) float32 {
	return math32.Sqrt(v.DistanceSqr(v1))
}

// Clone returns a copy of the value.
func (v Quaternion) Clone() vecTypes.Vector {
	return v
}

// CopyFrom copies v1's elements from index start onward into the receiver's copy and returns it; the caller's value is not modified. v1 must be a vec.Vector-backed or fixed vector (View must yield a Vector) and at most 4 elements are copied. It panics if start exceeds v1's length.
func (v Quaternion) CopyFrom(start int, v1 vecTypes.Vector) vecTypes.Vector {
	src := v1.View().(Vector)
	copy(v[:], src[start:])
	return v
}

// CopyTo copies the receiver's elements from index start onward into v1 and returns v1. The write is visible to the caller only when v1.View() aliases v1's storage (a vec.Vector); for a fixed-size v1 it writes into a temporary copy. It panics if start > 4 or v1.View() is not a vec.Vector.
func (v Quaternion) CopyTo(start int, v1 vecTypes.Vector) vecTypes.Vector {
	dst := v1.View().(Vector)
	copy(dst, v[start:])
	return v1
}

// Clamp returns the value with each component clamped to [min, max] component-wise; the caller's value is not modified. min and max must be Quaternion or it panics.
func (v Quaternion) Clamp(min, max vecTypes.Vector) vecTypes.Vector {
	minVec := min.(Quaternion)
	maxVec := max.(Quaternion)
	v[0] = math.Clamp(v[0], minVec[0], maxVec[0])
	v[1] = math.Clamp(v[1], minVec[1], maxVec[1])
	v[2] = math.Clamp(v[2], minVec[2], maxVec[2])
	v[3] = math.Clamp(v[3], minVec[3], maxVec[3])
	return v
}

// FillC returns a value with all four components set to c; the caller's value is not modified.
func (v Quaternion) FillC(c float32) vecTypes.Vector {
	v[0] = c
	v[1] = c
	v[2] = c
	v[3] = c
	return v
}

// Neg returns the value with all four components negated; the caller's value is not modified.
func (v Quaternion) Neg() vecTypes.Vector {
	v[0] = -v[0]
	v[1] = -v[1]
	v[2] = -v[2]
	v[3] = -v[3]
	return v
}

// Add returns the component-wise sum with v1, which must be a Quaternion (else it panics); the caller's value is not modified.
func (v Quaternion) Add(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Quaternion)
	v[0] += other[0]
	v[1] += other[1]
	v[2] += other[2]
	v[3] += other[3]
	return v
}

// AddC returns the value with c added to every component; the caller's value is not modified.
func (v Quaternion) AddC(c float32) vecTypes.Vector {
	v[0] += c
	v[1] += c
	v[2] += c
	v[3] += c
	return v
}

// Sub returns the component-wise difference v - v1, where v1 must be a Quaternion (else it panics); the caller's value is not modified.
func (v Quaternion) Sub(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Quaternion)
	v[0] -= other[0]
	v[1] -= other[1]
	v[2] -= other[2]
	v[3] -= other[3]
	return v
}

// SubC returns the value with c subtracted from every component; the caller's value is not modified.
func (v Quaternion) SubC(c float32) vecTypes.Vector {
	v[0] -= c
	v[1] -= c
	v[2] -= c
	v[3] -= c
	return v
}

// MulC returns the value with every component multiplied by c; the caller's value is not modified.
func (v Quaternion) MulC(c float32) vecTypes.Vector {
	v[0] *= c
	v[1] *= c
	v[2] *= c
	v[3] *= c
	return v
}

// MulCAdd returns v + c*v1 component-wise, where v1 must be a Quaternion (else it panics); the caller's value is not modified.
func (v Quaternion) MulCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Quaternion)
	v[0] += other[0] * c
	v[1] += other[1] * c
	v[2] += other[2] * c
	v[3] += other[3] * c
	return v
}

// MulCSub returns v - c*v1 component-wise, where v1 must be a Quaternion (else it panics); the caller's value is not modified.
func (v Quaternion) MulCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Quaternion)
	v[0] -= other[0] * c
	v[1] -= other[1] * c
	v[2] -= other[2] * c
	v[3] -= other[3] * c
	return v
}

// DivC returns the value with every component divided by c; the caller's value is not modified. It panics if c is 0.
func (v Quaternion) DivC(c float32) vecTypes.Vector {
	if c == 0 {
		panic("vec.Quaternion.DivC: divide by zero")
	}
	v[0] /= c
	v[1] /= c
	v[2] /= c
	v[3] /= c
	return v
}

// DivCAdd returns v + v1/c component-wise, where v1 must be a Quaternion (else it panics); it panics if c is 0. The caller's value is not modified.
func (v Quaternion) DivCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Quaternion.DivCAdd: divide by zero")
	}
	other := v1.(Quaternion)
	v[0] += other[0] / c
	v[1] += other[1] / c
	v[2] += other[2] / c
	v[3] += other[3] / c
	return v
}

// DivCSub returns v - v1/c component-wise, where v1 must be a Quaternion (else it panics); it panics if c is 0. The caller's value is not modified.
func (v Quaternion) DivCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Quaternion.DivCSub: divide by zero")
	}
	other := v1.(Quaternion)
	v[0] -= other[0] / c
	v[1] -= other[1] / c
	v[2] -= other[2] / c
	v[3] -= other[3] / c
	return v
}

// Normal returns the value scaled to unit length (divided by Magnitude); the caller's value is not modified. It panics if the magnitude is 0.
func (v Quaternion) Normal() vecTypes.Vector {
	m := v.Magnitude()
	if m == 0 {
		panic("vec.Quaternion.Normal: zero magnitude")
	}
	return v.DivC(m)
}

// NormalFast returns the value scaled by math.FastISqrt of SumSqr, an approximate inverse square root, so the result is only approximately unit length; the caller's value is not modified. It panics if SumSqr is 0.
func (v Quaternion) NormalFast() vecTypes.Vector {
	s := v.SumSqr()
	if s == 0 {
		panic("vec.Quaternion.NormalFast: zero magnitude")
	}
	return v.MulC(math.FastISqrt(s))
}

// Axis returns the first three components (x, y, z) as a Vector slice over the receiver's copy; it is not normalised.
func (v Quaternion) Axis() vecTypes.Vector {
	return Vector(v[:3])
}

// Theta returns the fourth component (w).
func (v Quaternion) Theta() float32 {
	return v[3]
}

// Conjugate returns the value with x, y and z negated and w unchanged; the caller's value is not modified.
func (v Quaternion) Conjugate() vecTypes.Vector {
	v[0] = -v[0]
	v[1] = -v[1]
	v[2] = -v[2]
	return v
}

// Roll returns the roll angle in radians, assuming the value is a unit quaternion in (x, y, z, w) order.
func (v Quaternion) Roll() float32 {
	return math32.Atan2(v[3]*v[0]+v[1]*v[2], 0.5-v[0]*v[0]-v[1]*v[1])
}

// Pitch returns the pitch angle in radians, assuming a unit quaternion in (x, y, z, w) order. At the poles (+-90 degrees) rounding can put 2(wy - xz) a step beyond +-1; a value within 1e-6 of the range is read as the pole, so a unit quaternion never gives NaN. The result is NaN if the asin argument is further outside [-1, 1] (e.g. a non-unit value).
func (v Quaternion) Pitch() float32 {
	return pitchOf(v[0], v[1], v[2], v[3])
}

// pitchOf is the pitch of the quaternion (x, y, z, w): Asin(2(wy - xz)), with an argument that rounding put up to poleSlack
// beyond +-1 clamped to it.
func pitchOf(x, y, z, w float32) float32 {
	const poleSlack = 1e-6
	s := -2.0 * (x*z - w*y)
	if s > 1 && s <= 1+poleSlack {
		s = 1
	} else if s < -1 && s >= -1-poleSlack {
		s = -1
	}
	return math32.Asin(s)
}

// Yaw returns the yaw angle in radians, assuming the value is a unit quaternion in (x, y, z, w) order.
func (v Quaternion) Yaw() float32 {
	return math32.Atan2(v[0]*v[1]+v[3]*v[2], 0.5-v[1]*v[1]-v[2]*v[2])
}

// Product returns the Hamilton product a*b, treating components as (x, y, z, w); the caller's value is not modified. b only needs to provide XYZW().
func (a Quaternion) Product(b vecTypes.Quaternion) vecTypes.Vector {
	bx, by, bz, bw := b.XYZW()
	x := a[3]*bx + a[0]*bw + a[1]*bz - a[2]*by
	y := a[3]*by - a[0]*bz + a[1]*bw + a[2]*bx
	z := a[3]*bz + a[0]*by - a[1]*bx + a[2]*bw
	w := a[3]*bw - a[0]*bx - a[1]*by - a[2]*bz
	a[0] = x
	a[1] = y
	a[2] = z
	a[3] = w
	return a
}

// Slerp returns the spherical interpolation from v to v1 (a Quaternion, else it panics) at parameter time, taking the shorter arc (the sign of v1 is flipped when the dot product is negative). spin adds spin*pi to the arc angle for extra turns. It falls back to linear weights when the inputs are nearly parallel, and the caller's value is not modified.
func (v Quaternion) Slerp(v1 vecTypes.Vector, time, spin float32) vecTypes.Vector {
	other := v1.(Quaternion)
	const slerpEpsilon = 1.0e-10
	var (
		k1, k2     float32
		angle      float32
		angleSpin  float32
		sinA, cosA float32
	)

	flipK2 := float32(1)
	cosA = v.Dot(v1)
	if cosA < 0 {
		cosA = -cosA
		flipK2 = -1
	}

	if (1 - cosA) < slerpEpsilon {
		k1 = 1 - time
		k2 = time
	} else {
		angle = math32.Acos(cosA)
		sinA = math32.Sin(angle)
		angleSpin = angle + spin*math32.Pi
		k1 = math32.Sin(angle-time*angleSpin) / sinA
		k2 = math32.Sin(time*angleSpin) / sinA
	}
	k2 *= flipK2

	v[0] = k1*v[0] + k2*other[0]
	v[1] = k1*v[1] + k2*other[1]
	v[2] = k1*v[2] + k2*other[2]
	v[3] = k1*v[3] + k2*other[3]
	return v
}

// SlerpLong is Slerp without the shorter-arc sign flip: it interpolates from v to v1 (a Quaternion, else it panics) along the arc given by the raw dot product, which is the long way round when the dot product is negative. Nearly opposite inputs keep a unit result; parallel inputs, and exactly opposite ones (the plane of the arc is undefined), get linear weights, so exactly opposite inputs give the zero vector at time 0.5. The caller's value is not modified.
func (v Quaternion) SlerpLong(v1 vecTypes.Vector, time, spin float32) vecTypes.Vector {
	other := v1.(Quaternion)
	cosA := v.Dot(v1)
	if cosA < 0 {
		slerpLongObtuse(v[:], other[:], cosA, time, spin)
		return v
	}
	k1, k2 := slerpLongWeights(cosA, time, spin)

	v[0] = k1*v[0] + k2*other[0]
	v[1] = k1*v[1] + k2*other[1]
	v[2] = k1*v[2] + k2*other[2]
	v[3] = k1*v[3] + k2*other[3]
	return v
}

// slerpLongWeights returns the weights k1, k2 of v and other in SlerpLong for cosA = v.other >= 0 (unit vectors), time and
// spin as in SlerpLong: the weights of Slerp, with the linear ones for parallel vectors (cosA = 1).
func slerpLongWeights(cosA, time, spin float32) (k1, k2 float32) {
	const slerpEpsilon = 1.0e-10
	if 1-cosA < slerpEpsilon {
		return 1 - time, time
	}
	angle := math32.Acos(cosA)
	sinA := math32.Sin(angle)
	angleSpin := angle + spin*math32.Pi
	return math32.Sin(angle-time*angleSpin) / sinA, math32.Sin(time*angleSpin) / sinA
}

// slerpLongObtuse interpolates the unit vector v in place towards the unit vector other along the long arc of SlerpLong
// for cosA = v.other < 0, time and spin as in SlerpLong.
//
// acos(cosA) loses the angle as cosA nears -1 (it rounds to -1 within 1e-7), and the weights (sin((1-t)w), sin(tw))/sin w
// cancel to a unit vector from terms of size 1/sin w. The arc is therefore built from v and the unit direction e of the
// part of other perpendicular to v, with sinA its length: other = cosA v + sinA e, w = atan2(sinA, cosA), and the
// interpolant is cos(t w) v + sin(t w) e, which is the same arc without the cancellation. Exactly opposite vectors (e is
// undefined) get linear weights.
func slerpLongObtuse(v, other []float32, cosA, time, spin float32) {
	const slerpEpsilon = 1.0e-10
	var perp float32
	for i := range v {
		d := other[i] - cosA*v[i]
		perp += d * d
	}
	sinA := math32.Sqrt(perp)
	if sinA < slerpEpsilon {
		for i := range v {
			v[i] = (1-time)*v[i] + time*other[i]
		}
		return
	}
	angle := math32.Atan2(sinA, cosA) + spin*math32.Pi
	c, s := math32.Cos(time*angle), math32.Sin(time*angle)/sinA
	for i := range v {
		v[i] = c*v[i] + s*(other[i]-cosA*v[i])
	}
}

// Multiply returns the component-wise (Hadamard) product with v1, which must be a Quaternion (else it panics); it is not the quaternion product (see Product). The caller's value is not modified.
func (v Quaternion) Multiply(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Quaternion)
	v[0] *= other[0]
	v[1] *= other[1]
	v[2] *= other[2]
	v[3] *= other[3]
	return v
}

// Dot returns the 4-component dot product with v1, which must be a Quaternion (else it panics).
func (v Quaternion) Dot(v1 vecTypes.Vector) float32 {
	other := v1.(Quaternion)
	return v[0]*other[0] + v[1]*other[1] + v[2]*other[2] + v[3]*other[3]
}

// Cross always panics; the cross product is not defined for Quaternion.
func (v Quaternion) Cross(vecTypes.Vector) vecTypes.Vector {
	panic("vec.Quaternion.Cross: unsupported operation")
}

// Refract2D always panics; refraction is not supported for Quaternion.
func (v Quaternion) Refract2D(vecTypes.Vector, float32, float32) (vecTypes.Vector, bool) {
	panic("vec.Quaternion.Refract2D: unsupported operation")
}

// Refract3D always panics; refraction is not supported for Quaternion.
func (v Quaternion) Refract3D(vecTypes.Vector, float32, float32) (vecTypes.Vector, bool) {
	panic("vec.Quaternion.Refract3D: unsupported operation")
}

// Reflect returns the component-wise value 2*(v.n)*n - v with n a Quaternion (else it panics), applied to all four components; n is not normalised. The caller's value is not modified.
func (v Quaternion) Reflect(n vecTypes.Vector) vecTypes.Vector {
	nVec := n.(Quaternion)
	d := v.Dot(n) * 2
	v[0] = -v[0] + d*nVec[0]
	v[1] = -v[1] + d*nVec[1]
	v[2] = -v[2] + d*nVec[2]
	v[3] = -v[3] + d*nVec[3]
	return v
}

// Interpolate returns the linear interpolation v + t*(v1-v) component-wise, with v1 a Quaternion (else it panics); t is not clamped. The caller's value is not modified.
func (v Quaternion) Interpolate(v1 vecTypes.Vector, t float32) vecTypes.Vector {
	other := v1.(Quaternion)
	v[0] = v[0] + t*(other[0]-v[0])
	v[1] = v[1] + t*(other[1]-v[1])
	v[2] = v[2] + t*(other[2]-v[2])
	v[3] = v[3] + t*(other[3]-v[3])
	return v
}

// Sum returns the sum of the four components.
func (v Quaternion) Sum() float32 {
	return v[0] + v[1] + v[2] + v[3]
}
