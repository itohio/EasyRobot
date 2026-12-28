package vec

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

var _ vecTypes.Vector = Vector4D{}

const vector4DSize = 4

// Vector4D is a fixed-size 4-component float32 vector stored by value; it also serves as a quaternion in (x, y, z, w) order. All methods use value receivers, so they operate on a copy and the result must be taken from the return value.
type Vector4D [4]float32

// Len returns 4.
func (v Vector4D) Len() int {
	return 4
}

// At returns component i (0 is x); it panics if i is out of range. It implements types.Indexer.
func (v Vector4D) At(i int) float32 { return v[i] }

// Release is a no-op; the array is stored by value.
func (v Vector4D) Release() {
}

// Sum returns the sum of the four components.
func (v Vector4D) Sum() float32 {
	return v[0] + v[1] + v[2] + v[3]
}

// View returns a Vector slice over the receiver's own copy of the array; it does not alias the caller's value.
func (v Vector4D) View() vecTypes.Vector {
	return Vector(v[:])
}

// Slice returns a Vector slice [start:end] of the receiver's copy, so writes through it do not affect the caller's value. A negative end means 4. It panics if the range is out of bounds.
func (v Vector4D) Slice(start, end int) vecTypes.Vector {
	if end < 0 {
		end = len(v)
	}
	return Vector(v[start:end])
}

// XY returns the x and y components (elements 0 and 1).
func (v Vector4D) XY() (float32, float32) {
	return v[0], v[1]
}

// XYZ returns the x, y and z components (elements 0 to 2).
func (v Vector4D) XYZ() (float32, float32, float32) {
	return v[0], v[1], v[2]
}

// XYZW returns the x, y, z and w components (elements 0 to 3).
func (v Vector4D) XYZW() (float32, float32, float32, float32) {
	return v[0], v[1], v[2], v[3]
}

// SumSqr returns the sum of squares of the four components.
func (v Vector4D) SumSqr() float32 {
	return v[0]*v[0] + v[1]*v[1] + v[2]*v[2] + v[3]*v[3]
}

// Magnitude returns the Euclidean length, sqrt(SumSqr).
func (v Vector4D) Magnitude() float32 {
	return math32.Sqrt(v.SumSqr())
}

// DistanceSqr returns the squared Euclidean distance to v1, which must be a Vector4D (else it panics).
func (v Vector4D) DistanceSqr(v1 vecTypes.Vector) float32 {
	other := v1.(Vector4D)
	d0 := v[0] - other[0]
	d1 := v[1] - other[1]
	d2 := v[2] - other[2]
	d3 := v[3] - other[3]
	return d0*d0 + d1*d1 + d2*d2 + d3*d3
}

// Distance returns the Euclidean distance to v1, sqrt(DistanceSqr); v1 must be a Vector4D (else it panics).
func (v Vector4D) Distance(v1 vecTypes.Vector) float32 {
	return math32.Sqrt(v.DistanceSqr(v1))
}

// Clone returns a copy of the value.
func (v Vector4D) Clone() vecTypes.Vector {
	return v
}

// CopyFrom copies v1's elements from index start onward into the receiver's copy and returns it; the caller's value is not modified. v1 must be a vec.Vector-backed or fixed vector (View must yield a Vector) and at most 4 elements are copied. It panics if start exceeds v1's length.
func (v Vector4D) CopyFrom(start int, v1 vecTypes.Vector) vecTypes.Vector {
	src := v1.View().(Vector)
	copy(v[:], src[start:])
	return v
}

// CopyTo copies the receiver's elements from index start onward into v1 and returns v1. The write is visible to the caller only when v1.View() aliases v1's storage (a vec.Vector); for a fixed-size v1 it writes into a temporary copy. It panics if start > 4 or v1.View() is not a vec.Vector.
func (v Vector4D) CopyTo(start int, v1 vecTypes.Vector) vecTypes.Vector {
	dst := v1.View().(Vector)
	copy(dst, v[start:])
	return v1
}

// Clamp returns the value with each component clamped to [min, max] component-wise; the caller's value is not modified. min and max must be Vector4D or it panics.
func (v Vector4D) Clamp(min, max vecTypes.Vector) vecTypes.Vector {
	minVec := min.(Vector4D)
	maxVec := max.(Vector4D)
	v[0] = math.Clamp(v[0], minVec[0], maxVec[0])
	v[1] = math.Clamp(v[1], minVec[1], maxVec[1])
	v[2] = math.Clamp(v[2], minVec[2], maxVec[2])
	v[3] = math.Clamp(v[3], minVec[3], maxVec[3])
	return v
}

// FillC returns a value with all four components set to c; the caller's value is not modified.
func (v Vector4D) FillC(c float32) vecTypes.Vector {
	v[0] = c
	v[1] = c
	v[2] = c
	v[3] = c
	return v
}

// Neg returns the value with all four components negated; the caller's value is not modified.
func (v Vector4D) Neg() vecTypes.Vector {
	v[0] = -v[0]
	v[1] = -v[1]
	v[2] = -v[2]
	v[3] = -v[3]
	return v
}

// Add returns the component-wise sum with v1, which must be a Vector4D (else it panics); the caller's value is not modified.
func (v Vector4D) Add(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector4D)
	v[0] += other[0]
	v[1] += other[1]
	v[2] += other[2]
	v[3] += other[3]
	return v
}

// AddC returns the value with c added to every component; the caller's value is not modified.
func (v Vector4D) AddC(c float32) vecTypes.Vector {
	v[0] += c
	v[1] += c
	v[2] += c
	v[3] += c
	return v
}

// Sub returns the component-wise difference v - v1, where v1 must be a Vector4D (else it panics); the caller's value is not modified.
func (v Vector4D) Sub(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector4D)
	v[0] -= other[0]
	v[1] -= other[1]
	v[2] -= other[2]
	v[3] -= other[3]
	return v
}

// SubC returns the value with c subtracted from every component; the caller's value is not modified.
func (v Vector4D) SubC(c float32) vecTypes.Vector {
	v[0] -= c
	v[1] -= c
	v[2] -= c
	v[3] -= c
	return v
}

// MulC returns the value with every component multiplied by c; the caller's value is not modified.
func (v Vector4D) MulC(c float32) vecTypes.Vector {
	v[0] *= c
	v[1] *= c
	v[2] *= c
	v[3] *= c
	return v
}

// MulCAdd returns v + c*v1 component-wise, where v1 must be a Vector4D (else it panics); the caller's value is not modified.
func (v Vector4D) MulCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector4D)
	v[0] += other[0] * c
	v[1] += other[1] * c
	v[2] += other[2] * c
	v[3] += other[3] * c
	return v
}

// MulCSub returns v - c*v1 component-wise, where v1 must be a Vector4D (else it panics); the caller's value is not modified.
func (v Vector4D) MulCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector4D)
	v[0] -= other[0] * c
	v[1] -= other[1] * c
	v[2] -= other[2] * c
	v[3] -= other[3] * c
	return v
}

// DivC returns the value with every component divided by c; the caller's value is not modified. It panics if c is 0.
func (v Vector4D) DivC(c float32) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector4D.DivC: divide by zero")
	}
	v[0] /= c
	v[1] /= c
	v[2] /= c
	v[3] /= c
	return v
}

// DivCAdd returns v + v1/c component-wise, where v1 must be a Vector4D (else it panics); it panics if c is 0. The caller's value is not modified.
func (v Vector4D) DivCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector4D.DivCAdd: divide by zero")
	}
	other := v1.(Vector4D)
	v[0] += other[0] / c
	v[1] += other[1] / c
	v[2] += other[2] / c
	v[3] += other[3] / c
	return v
}

// DivCSub returns v - v1/c component-wise, where v1 must be a Vector4D (else it panics); it panics if c is 0. The caller's value is not modified.
func (v Vector4D) DivCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector4D.DivCSub: divide by zero")
	}
	other := v1.(Vector4D)
	v[0] -= other[0] / c
	v[1] -= other[1] / c
	v[2] -= other[2] / c
	v[3] -= other[3] / c
	return v
}

// Normal returns the value scaled to unit length (divided by Magnitude); the caller's value is not modified. It panics if the magnitude is 0.
func (v Vector4D) Normal() vecTypes.Vector {
	m := v.Magnitude()
	if m == 0 {
		panic("vec.Vector4D.Normal: zero magnitude")
	}
	return v.DivC(m)
}

// NormalFast returns the value scaled by math.FastISqrt of SumSqr, an approximate inverse square root, so the result is only approximately unit length; the caller's value is not modified. It panics if SumSqr is 0.
func (v Vector4D) NormalFast() vecTypes.Vector {
	s := v.SumSqr()
	if s == 0 {
		panic("vec.Vector4D.NormalFast: zero magnitude")
	}
	return v.MulC(math.FastISqrt(s))
}

// Axis returns the first three components (x, y, z) as a Vector slice over the receiver's copy; it is not normalised.
func (v Vector4D) Axis() vecTypes.Vector {
	return Vector(v[:3])
}

// Theta returns the fourth component (w).
func (v Vector4D) Theta() float32 {
	return v[3]
}

// Conjugate returns the value with x, y and z negated and w unchanged; the caller's value is not modified.
func (v Vector4D) Conjugate() vecTypes.Vector {
	v[0] = -v[0]
	v[1] = -v[1]
	v[2] = -v[2]
	return v
}

// Roll returns the roll angle in radians, assuming the value is a unit quaternion in (x, y, z, w) order.
func (v Vector4D) Roll() float32 {
	return math32.Atan2(v[3]*v[0]+v[1]*v[2], 0.5-v[0]*v[0]-v[1]*v[1])
}

// Pitch returns the pitch angle in radians, assuming a unit quaternion in (x, y, z, w) order; at the poles rounding can put 2(wy - xz) a step beyond +-1; a value within 1e-6 of the range is read as the pole, so a unit quaternion never gives NaN. The result is NaN if the asin argument is further outside [-1, 1] (e.g. a non-unit value).
func (v Vector4D) Pitch() float32 {
	return pitchOf(v[0], v[1], v[2], v[3])
}

// Yaw returns the yaw angle in radians, assuming the value is a unit quaternion in (x, y, z, w) order.
func (v Vector4D) Yaw() float32 {
	return math32.Atan2(v[0]*v[1]+v[3]*v[2], 0.5-v[1]*v[1]-v[2]*v[2])
}

// Product returns the Hamilton product a*b, treating components as (x, y, z, w); the caller's value is not modified. b must be a Vector4D or it panics.
func (a Vector4D) Product(b vecTypes.Quaternion) vecTypes.Vector {
	other := b.(Vector4D)
	x := a[3]*other[0] + a[0]*other[3] + a[1]*other[2] - a[2]*other[1]
	y := a[3]*other[1] - a[0]*other[2] + a[1]*other[3] + a[2]*other[0]
	z := a[3]*other[2] + a[0]*other[1] - a[1]*other[0] + a[2]*other[3]
	w := a[3]*other[3] - a[0]*other[0] - a[1]*other[1] - a[2]*other[2]
	a[0] = x
	a[1] = y
	a[2] = z
	a[3] = w
	return a
}

// Slerp returns the spherical interpolation from v to v1 (a Vector4D, else it panics) at parameter time, taking the shorter arc (the sign of v1 is flipped when the dot product is negative). spin adds spin*pi to the arc angle for extra turns. It falls back to linear weights when the inputs are nearly parallel, and the caller's value is not modified.
func (v Vector4D) Slerp(v1 vecTypes.Vector, time, spin float32) vecTypes.Vector {
	other := v1.(Vector4D)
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

// SlerpLong is Slerp without the shorter-arc sign flip: it interpolates from v to v1 (a Vector4D, else it panics) along the arc given by the raw dot product, which is the long way round when the dot product is negative. Nearly opposite inputs keep a unit result; parallel inputs, and exactly opposite ones (the plane of the arc is undefined), get linear weights, so exactly opposite inputs give the zero vector at time 0.5. The caller's value is not modified.
func (v Vector4D) SlerpLong(v1 vecTypes.Vector, time, spin float32) vecTypes.Vector {
	other := v1.(Vector4D)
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

// Multiply returns the component-wise (Hadamard) product with v1, which must be a Vector4D (else it panics); it is not the quaternion product (see Product). The caller's value is not modified.
func (v Vector4D) Multiply(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector4D)
	v[0] *= other[0]
	v[1] *= other[1]
	v[2] *= other[2]
	v[3] *= other[3]
	return v
}

// Dot returns the 4-component dot product with v1, which must be a Vector4D (else it panics).
func (v Vector4D) Dot(v1 vecTypes.Vector) float32 {
	other := v1.(Vector4D)
	return v[0]*other[0] + v[1]*other[1] + v[2]*other[2] + v[3]*other[3]
}

// Cross always panics; the cross product is not defined for Vector4D.
func (v Vector4D) Cross(vecTypes.Vector) vecTypes.Vector {
	panic("vec.Vector4D.Cross: unsupported operation")
}

// Refract2D always panics; refraction is not supported for Vector4D.
func (v Vector4D) Refract2D(vecTypes.Vector, float32, float32) (vecTypes.Vector, bool) {
	panic("vec.Vector4D.Refract2D: unsupported operation")
}

// Refract3D always panics; refraction is not supported for Vector4D.
func (v Vector4D) Refract3D(vecTypes.Vector, float32, float32) (vecTypes.Vector, bool) {
	panic("vec.Vector4D.Refract3D: unsupported operation")
}

// Reflect returns the component-wise value 2*(v.n)*n - v with n a Vector4D (else it panics), applied to all four components; n is not normalised. The caller's value is not modified.
func (v Vector4D) Reflect(n vecTypes.Vector) vecTypes.Vector {
	nVec := n.(Vector4D)
	d := v.Dot(n) * 2
	v[0] = -v[0] + d*nVec[0]
	v[1] = -v[1] + d*nVec[1]
	v[2] = -v[2] + d*nVec[2]
	v[3] = -v[3] + d*nVec[3]
	return v
}

// Interpolate returns the linear interpolation v + t*(v1-v) component-wise, with v1 a Vector4D (else it panics); t is not clamped. The caller's value is not modified.
func (v Vector4D) Interpolate(v1 vecTypes.Vector, t float32) vecTypes.Vector {
	other := v1.(Vector4D)
	v[0] = v[0] + t*(other[0]-v[0])
	v[1] = v[1] + t*(other[1]-v[1])
	v[2] = v[2] + t*(other[2]-v[2])
	v[3] = v[3] + t*(other[3]-v[3])
	return v
}
