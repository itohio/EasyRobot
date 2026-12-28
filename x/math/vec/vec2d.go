package vec

import (
	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

var _ vecTypes.Vector = Vector2D{}

// Vector2D is a 2-element float32 array implementing vecTypes.Vector. It is a value type: every
// method has a value receiver, so mutating methods (Add, MulC, ...) change a copy and the result
// must be taken from the returned vector; the caller's variable is unchanged. Binary operands
// must be Vector2D.
type Vector2D [2]float32

// Len returns 2.
func (v Vector2D) Len() int {
	return 2
}

// At returns component i (0 is x); it panics if i is out of range. It implements types.Indexer.
func (v Vector2D) At(i int) float32 { return v[i] }

// Sum returns v[0]+v[1].
func (v Vector2D) Sum() float32 {
	return v[0] + v[1]
}

// Release does nothing.
func (v Vector2D) Release() {
}

// View returns a Vector over a copy of v's elements; writes through it do not affect the caller's
// Vector2D.
func (v Vector2D) View() vecTypes.Vector {
	return Vector(v[:])
}

// Slice returns a Vector over v[start:end] of a copy of v; a negative end means 2. Writes through
// it do not affect the caller's Vector2D. It panics if the range is invalid.
func (v Vector2D) Slice(start, end int) vecTypes.Vector {
	if end < 0 {
		end = len(v)
	}
	return Vector(v[start:end])
}

// XY returns v[0], v[1].
func (v Vector2D) XY() (float32, float32) {
	return v[0], v[1]
}

// XYZ returns v[0], v[1] and 0 for z.
func (v Vector2D) XYZ() (float32, float32, float32) {
	return v[0], v[1], 0
}

// XYZW returns v[0], v[1] and 0 for z and w.
func (v Vector2D) XYZW() (float32, float32, float32, float32) {
	return v[0], v[1], 0, 0
}

// SumSqr returns the sum of the squares of the two components.
func (v Vector2D) SumSqr() float32 {
	return v[0]*v[0] + v[1]*v[1]
}

// Magnitude returns the Euclidean length, sqrt(SumSqr).
func (v Vector2D) Magnitude() float32 {
	return math32.Sqrt(v.SumSqr())
}

// DistanceSqr returns the squared Euclidean distance to v1, which must be a Vector2D (panics
// otherwise).
func (v Vector2D) DistanceSqr(v1 vecTypes.Vector) float32 {
	other := v1.(Vector2D)
	dx := v[0] - other[0]
	dy := v[1] - other[1]
	return dx*dx + dy*dy
}

// Distance returns the Euclidean distance to v1, which must be a Vector2D (panics otherwise).
func (v Vector2D) Distance(v1 vecTypes.Vector) float32 {
	return math32.Sqrt(v.DistanceSqr(v1))
}

// Clone returns a copy of v (arrays are values).
func (v Vector2D) Clone() vecTypes.Vector {
	return v
}

// CopyFrom copies v1[start:] (v1 viewed as a Vector) into a copy of v, up to 2 elements, and
// returns that copy; the caller's v is not modified.
func (v Vector2D) CopyFrom(start int, v1 vecTypes.Vector) vecTypes.Vector {
	src := v1.View().(Vector)
	copy(v[:], src[start:])
	return v
}

// CopyTo copies v[start:] into v1's View, up to its length, and returns v1. Only a Vector
// v1 is actually written (a Vector2D's View is a copy). It panics if start > 2.
func (v Vector2D) CopyTo(start int, v1 vecTypes.Vector) vecTypes.Vector {
	dst := v1.View().(Vector)
	copy(dst, v[start:])
	return v1
}

// Clamp limits each element of v to [min[i], max[i]] and returns the result. min and max must be
// Vector2D (panics otherwise); the receiver is a copy so the caller's v is unchanged.
func (v Vector2D) Clamp(min, max vecTypes.Vector) vecTypes.Vector {
	minVec := min.(Vector2D)
	maxVec := max.(Vector2D)
	v[0] = math.Clamp(v[0], minVec[0], maxVec[0])
	v[1] = math.Clamp(v[1], minVec[1], maxVec[1])
	return v
}

// FillC returns a Vector2D with both elements set to c.
func (v Vector2D) FillC(c float32) vecTypes.Vector {
	v[0] = c
	v[1] = c
	return v
}

// Neg returns v negated.
func (v Vector2D) Neg() vecTypes.Vector {
	v[0] = -v[0]
	v[1] = -v[1]
	return v
}

// Add returns v + v1, where v1 must be a Vector2D (panics otherwise).
func (v Vector2D) Add(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector2D)
	v[0] += other[0]
	v[1] += other[1]
	return v
}

// AddC returns v with c added to both elements.
func (v Vector2D) AddC(c float32) vecTypes.Vector {
	v[0] += c
	v[1] += c
	return v
}

// Sub returns v - v1, where v1 must be a Vector2D (panics otherwise).
func (v Vector2D) Sub(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector2D)
	v[0] -= other[0]
	v[1] -= other[1]
	return v
}

// SubC returns v with c subtracted from both elements.
func (v Vector2D) SubC(c float32) vecTypes.Vector {
	v[0] -= c
	v[1] -= c
	return v
}

// MulC returns v with both elements multiplied by c.
func (v Vector2D) MulC(c float32) vecTypes.Vector {
	v[0] *= c
	v[1] *= c
	return v
}

// MulCAdd returns v + c*v1, where v1 must be a Vector2D (panics otherwise).
func (v Vector2D) MulCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector2D)
	v[0] += other[0] * c
	v[1] += other[1] * c
	return v
}

// MulCSub returns v - c*v1, where v1 must be a Vector2D (panics otherwise).
func (v Vector2D) MulCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector2D)
	v[0] -= other[0] * c
	v[1] -= other[1] * c
	return v
}

// DivC returns v with both elements divided by c. It panics if c is 0.
func (v Vector2D) DivC(c float32) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector2D.DivC: divide by zero")
	}
	v[0] /= c
	v[1] /= c
	return v
}

// DivCAdd returns v + v1/c, where v1 must be a Vector2D. It panics if c is 0.
func (v Vector2D) DivCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector2D.DivCAdd: divide by zero")
	}
	other := v1.(Vector2D)
	v[0] += other[0] / c
	v[1] += other[1] / c
	return v
}

// DivCSub returns v - v1/c, where v1 must be a Vector2D. It panics if c is 0.
func (v Vector2D) DivCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector2D.DivCSub: divide by zero")
	}
	other := v1.(Vector2D)
	v[0] -= other[0] / c
	v[1] -= other[1] / c
	return v
}

// Normal returns v divided by Magnitude, a unit vector. It panics if Magnitude is 0.
func (v Vector2D) Normal() vecTypes.Vector {
	m := v.Magnitude()
	if m == 0 {
		panic("vec.Vector2D.Normal: zero magnitude")
	}
	return v.DivC(m)
}

// NormalFast returns v scaled by the fast inverse square root of SumSqr, so the result is only
// approximately unit length. It panics if SumSqr is 0.
func (v Vector2D) NormalFast() vecTypes.Vector {
	s := v.SumSqr()
	if s == 0 {
		panic("vec.Vector2D.NormalFast: zero magnitude")
	}
	return v.MulC(math.FastISqrt(s))
}

// Multiply returns the element-wise product of v and v1, which must be a Vector2D (panics
// otherwise).
func (v Vector2D) Multiply(v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.(Vector2D)
	v[0] *= other[0]
	v[1] *= other[1]
	return v
}

// Dot returns the dot product with v1, which must be a Vector2D (panics otherwise).
func (v Vector2D) Dot(v1 vecTypes.Vector) float32 {
	other := v1.(Vector2D)
	return v[0]*other[0] + v[1]*other[1]
}

// Cross returns a Vector3D that is the cross product of the 3D-equivalent vectors from 2D vectors.
// That is, it lifts both 2D vectors to Z=0 in 3D and returns the cross product as a Vector3D.
func (v Vector2D) Cross(v1 vecTypes.Vector) vecTypes.Vector {
	other, ok := v1.(Vector2D)
	if !ok {
		panic("vec.Vector2D.Cross: input is not a Vector2D")
	}
	// The cross product in 3D of (x1, y1, 0) and (x2, y2, 0) yields (0, 0, x1*y2 - y1*x2)
	z := v[0]*other[1] - v[1]*other[0]
	return Vector3D{0, 0, z}
}

// Refract2D refracts the direction v through a surface with unit normal n (a Vector2D) going from
// index ni to nt. It returns the refracted vector and true, or v unchanged and false on total
// internal reflection.
func (v Vector2D) Refract2D(n vecTypes.Vector, ni, nt float32) (vecTypes.Vector, bool) {
	nVec := n.(Vector2D)
	NdotV := nVec[0]*v[0] + nVec[1]*v[1]
	var nMult float32
	if NdotV > 0 {
		nMult = ni / nt
	} else {
		nMult = nt / ni
	}

	sinT := Vector2D{}
	cosV := Vector2D{}
	cosV[0] = nVec[0] * NdotV
	cosV[1] = nVec[1] * NdotV
	sinT[0] = (cosV[0] - v[0]) * nMult
	sinT[1] = (cosV[1] - v[1]) * nMult
	lenSinT := sinT[0]*sinT[0] + sinT[1]*sinT[1]
	if lenSinT >= 1 {
		return v, false
	}
	NdotT := math32.Sqrt(1 - lenSinT)
	if NdotV < 0 {
		NdotT = -NdotT
	}
	v[0] = sinT[0] - nVec[0]*NdotT
	v[1] = sinT[1] - nVec[1]*NdotT

	return v, true
}

// Refract3D always panics: refraction in 3D is unsupported for Vector2D.
func (v Vector2D) Refract3D(vecTypes.Vector, float32, float32) (vecTypes.Vector, bool) {
	panic("vec.Vector2D.Refract3D: unsupported operation")
}

// Reflect returns v reflected about the unit normal n (a Vector2D): -v + 2(v·n)n.
func (v Vector2D) Reflect(n vecTypes.Vector) vecTypes.Vector {
	nVec := n.(Vector2D)
	d := v.Dot(n)
	v[0] = -v[0] + 2*d*nVec[0]
	v[1] = -v[1] + 2*d*nVec[1]
	return v
}

// Interpolate returns v linearly interpolated towards v1 (a Vector2D) by t: 0 gives v, 1 gives
// v1.
func (v Vector2D) Interpolate(v1 vecTypes.Vector, t float32) vecTypes.Vector {
	other := v1.(Vector2D)
	v[0] = v[0] + t*(other[0]-v[0])
	v[1] = v[1] + t*(other[1]-v[1])
	return v
}

// Axis always panics: it is unsupported for Vector2D.
func (v Vector2D) Axis() vecTypes.Vector {
	panic("vec.Vector2D.Axis: unsupported operation")
}

// Theta always panics: it is unsupported for Vector2D.
func (v Vector2D) Theta() float32 {
	panic("vec.Vector2D.Theta: unsupported operation")
}

// Conjugate always panics: it is unsupported for Vector2D.
func (v Vector2D) Conjugate() vecTypes.Vector {
	panic("vec.Vector2D.Conjugate: unsupported operation")
}

// Roll always panics: it is unsupported for Vector2D.
func (v Vector2D) Roll() float32 {
	panic("vec.Vector2D.Roll: unsupported operation")
}

// Pitch always panics: it is unsupported for Vector2D.
func (v Vector2D) Pitch() float32 {
	panic("vec.Vector2D.Pitch: unsupported operation")
}

// Yaw always panics: it is unsupported for Vector2D.
func (v Vector2D) Yaw() float32 {
	panic("vec.Vector2D.Yaw: unsupported operation")
}

// Product always panics: it is unsupported for Vector2D.
func (v Vector2D) Product(vecTypes.Quaternion) vecTypes.Vector {
	panic("vec.Vector2D.Product: unsupported operation")
}

// Slerp computes the spherical linear interpolation between v and v1 at fraction t.
// tol is unused here for compatibility, but not typically needed for 2D SLERP.
// Algorithm: standard 2D slerp between normalized vectors.
func (v Vector2D) Slerp(v1 vecTypes.Vector, t float32, tol float32) vecTypes.Vector {
	other := v1.(Vector2D)

	// Normalize v and other
	var vNorm, oNorm Vector2D
	copy(vNorm[:], v[:])
	copy(oNorm[:], other[:])
	vNorm = vNorm.Normal().(Vector2D)
	oNorm = oNorm.Normal().(Vector2D)

	// Compute dot product and clamp to [-1, 1]
	dot := vNorm.Dot(oNorm)
	if dot > 1.0 {
		dot = 1.0
	}
	if dot < -1.0 {
		dot = -1.0
	}

	// Linear interpolation if angle is too small
	const epsilon = 1e-6
	if math32.Abs(dot) > 1.0-epsilon {
		return vNorm.Interpolate(oNorm, t)
	}

	theta := math32.Acos(dot)
	sinTheta := math32.Sin(theta)

	a := math32.Sin((1-t)*theta) / sinTheta
	b := math32.Sin(t*theta) / sinTheta

	return Vector2D{
		vNorm[0]*a + oNorm[0]*b,
		vNorm[1]*a + oNorm[1]*b,
	}
}

// SlerpLong computes the "long" path spherical interpolation between v and v1 at fraction t.
// Equivalent to negating one vector if the dot is positive, then slerping.
func (v Vector2D) SlerpLong(v1 vecTypes.Vector, t float32, tol float32) vecTypes.Vector {
	other := v1.(Vector2D)

	// Normalize v and other
	var vNorm, oNorm Vector2D
	copy(vNorm[:], v[:])
	copy(oNorm[:], other[:])
	vNorm = vNorm.Normal().(Vector2D)
	oNorm = oNorm.Normal().(Vector2D)

	// Compute dot product and clamp to [-1, 1]
	dot := vNorm.Dot(oNorm)
	if dot > 1.0 {
		dot = 1.0
	}
	if dot < -1.0 {
		dot = -1.0
	}

	// Take the long way around the sphere by negating one vector if dot > 0
	if dot > 0 {
		oNorm[0] = -oNorm[0]
		oNorm[1] = -oNorm[1]
		dot = vNorm.Dot(oNorm)
		if dot < -1.0 {
			dot = -1.0
		}
	}

	// Linear interpolation if angle is too small
	const epsilon = 1e-6
	if math32.Abs(dot) > 1.0-epsilon {
		return vNorm.Interpolate(oNorm, t)
	}

	theta := math32.Acos(dot)
	sinTheta := math32.Sin(theta)

	a := math32.Sin((1-t)*theta) / sinTheta
	b := math32.Sin(t*theta) / sinTheta

	return Vector2D{
		vNorm[0]*a + oNorm[0]*b,
		vNorm[1]*a + oNorm[1]*b,
	}
}
