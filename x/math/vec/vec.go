package vec

import (
	"strconv"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

var _ vecTypes.Vector = (Vector)(nil)

// Vector is a float32 slice implementing vecTypes.Vector. Methods that return a vector mutate the
// receiver's memory in place and return it, never a copy; copies share memory unless made with
// Clone.
type Vector []float32

// New returns a zero-filled Vector of the given length.
func New(size int) Vector {
	return make(Vector, size)
}

// NewFrom returns a Vector over the given values. It does not copy: when called with a slice
// (v...) the result aliases that slice.
func NewFrom(v ...float32) Vector {
	return v[:]
}

// Len returns the number of elements.
func (v Vector) Len() int {
	return len(v)
}

// At returns element i of the slice; it panics if i is out of range. It implements types.Indexer.
func (v Vector) At(i int) float32 { return v[i] }

// Release does nothing; Vector is garbage collected.
func (v Vector) Release() {
}

// View returns v itself as a vecTypes.Vector sharing the same memory (no copy).
func (v Vector) View() vecTypes.Vector {
	return Vector(v[:])
}

// Sum returns the sum of the elements; 0 for an empty vector.
func (v Vector) Sum() float32 {
	if len(v) == 0 {
		return 0
	}
	return fp32.Sum(v, len(v), 1)
}

// Slice returns the sub-vector v[start:end] sharing v's memory; a negative end means len(v). It
// panics if the range is invalid.
func (v Vector) Slice(start, end int) vecTypes.Vector {
	if end < 0 {
		end = len(v)
	}
	return v[start:end]
}

// XY returns the first two elements. It panics if len(v) < 2.
func (v Vector) XY() (float32, float32) {
	return v[0], v[1]
}

// XYZ returns the first three elements. It panics if len(v) < 3.
func (v Vector) XYZ() (float32, float32, float32) {
	return v[0], v[1], v[2]
}

// XYZW returns the first four elements. It panics if len(v) < 4.
func (v Vector) XYZW() (float32, float32, float32, float32) {
	return v[0], v[1], v[2], v[3]
}

// SumSqr returns the sum of squares of the elements (the squared length); 0 for an empty vector.
func (v Vector) SumSqr() float32 {
	if len(v) == 0 {
		return 0
	}
	return fp32.SqrSum(v, len(v), 1)
}

// Magnitude returns the Euclidean length, sqrt(SumSqr).
func (v Vector) Magnitude() float32 {
	return math32.Sqrt(v.SumSqr())
}

// DistanceSqr returns the squared Euclidean distance between v and v1 without modifying either.
// v1 must be a Vector or have a Vector view, at least as long as v.
func (v Vector) DistanceSqr(v1 vecTypes.Vector) float32 {
	other := v1.View().(Vector)
	clone := v.Clone().(Vector)
	clone.Sub(other)
	return clone.SumSqr()
}

// Distance returns the Euclidean distance between v and v1 without modifying either.
func (v Vector) Distance(v1 vecTypes.Vector) float32 {
	return math32.Sqrt(v.DistanceSqr(v1))
}

// Clone returns a newly allocated copy of v, or nil if v is nil.
func (v Vector) Clone() vecTypes.Vector {
	if v == nil {
		return nil
	}

	clone := make(Vector, len(v))
	copy(clone, v)
	return clone
}

// CopyFrom copies v1[start:] into v, up to len(v) elements, and returns v. It panics if start >
// len(v1).
func (v Vector) CopyFrom(start int, v1 vecTypes.Vector) vecTypes.Vector {
	src := v1.View().(Vector)
	copy(v, src[start:])
	return v
}

// CopyTo copies v[start:] into v1, up to len(v1) elements, and returns v1. It panics if start >
// len(v).
func (v Vector) CopyTo(start int, v1 vecTypes.Vector) vecTypes.Vector {
	dst := v1.View().(Vector)
	copy(dst, v[start:])
	return v1
}

// Clamp limits each element of v in place to [min[i], max[i]] and returns v. min and max must be
// Vectors (or views) at least as long as v; it panics otherwise.
func (v Vector) Clamp(min, max vecTypes.Vector) vecTypes.Vector {
	minVec := min.View().(Vector)
	maxVec := max.View().(Vector)
	for i := range v {
		v[i] = math.Clamp(v[i], minVec[i], maxVec[i])
	}
	return v
}

// FillC sets every element of v to c in place and returns v.
func (v Vector) FillC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	for i := range v {
		v[i] = c
	}
	return v
}

// Neg negates every element of v in place and returns v.
func (v Vector) Neg() vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.Scal(v, 1, len(v), -1.0)
	return v
}

// Add adds v1 element-wise into v in place and returns v. v1 must be at least as long as v.
func (v Vector) Add(v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), 1.0)
	return v
}

// AddC adds c to every element of v in place and returns v.
func (v Vector) AddC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.SumArrInPlace(v, c, len(v))
	return v
}

// Sub subtracts v1 element-wise from v in place and returns v. v1 must be at least as long as v.
func (v Vector) Sub(v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), -1.0)
	return v
}

// SubC subtracts c from every element of v in place and returns v.
func (v Vector) SubC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.DiffArrInPlace(v, c, len(v))
	return v
}

// MulC multiplies every element of v by c in place and returns v.
func (v Vector) MulC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.Scal(v, 1, len(v), c)
	return v
}

// MulCAdd computes v += c*v1 element-wise in place and returns v. v1 must be at least as long as
// v.
func (v Vector) MulCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), c)
	return v
}

// MulCSub computes v -= c*v1 element-wise in place and returns v. v1 must be at least as long as
// v.
func (v Vector) MulCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), -c)
	return v
}

// DivC divides every element of v by c in place and returns v. It panics if c is 0, as every other vec
// type does.
func (v Vector) DivC(c float32) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector.DivC: divide by zero")
	}
	if len(v) == 0 {
		return v
	}
	fp32.Scal(v, 1, len(v), 1.0/c)
	return v
}

// DivCAdd computes v += v1/c element-wise in place and returns v. It panics if c is 0, as every other vec
// type does.
func (v Vector) DivCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector.DivCAdd: divide by zero")
	}
	other := v1.View().(Vector)
	for i := range v {
		v[i] += other[i] / c
	}
	return v
}

// DivCSub computes v -= v1/c element-wise in place and returns v. It panics if c is 0, as every other vec
// type does.
func (v Vector) DivCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if c == 0 {
		panic("vec.Vector.DivCSub: divide by zero")
	}
	other := v1.View().(Vector)
	for i := range v {
		v[i] -= other[i] / c
	}
	return v
}

// Normal scales v in place to unit length (divides by Magnitude) and returns v. A zero vector is
// left unchanged.
func (v Vector) Normal() vecTypes.Vector {
	d := v.Magnitude()
	if d == 0 {
		return v
	}
	return v.DivC(d)
}

// NormalFast scales v in place by the fast inverse square root of SumSqr, so the result is only
// approximately unit length. Returns v.
func (v Vector) NormalFast() vecTypes.Vector {
	d := v.SumSqr()
	return v.MulC(math.FastISqrt(d))
}

// requireLen panics unless v has at least n elements. method names the caller in the message.
// It is small enough to inline: the guard compares and the message is built out of line.
func (v Vector) requireLen(method string, n int) {
	if len(v) < n {
		panicShortVector(method, n)
	}
}

// panicShortVector panics with the one message every length guard of Vector uses. It stays
// out of line so that the guards inline.
//
//go:noinline
func panicShortVector(method string, n int) {
	panic("vec.Vector." + method + ": requires length >= " + strconv.Itoa(n))
}

// Axis returns the first three elements (the quaternion's vector part x, y, z) as a view sharing
// v's memory. It panics if len(v) < 3.
func (v Vector) Axis() vecTypes.Vector {
	v.requireLen("Axis", 3)
	return v[:3]
}

// Theta returns v[3], the w component of the quaternion [x y z w]. It panics if len(v) < 4.
func (v Vector) Theta() float32 {
	v.requireLen("Theta", 4)
	return v[3]
}

// Conjugate negates the x, y, z elements in place (quaternion conjugate for a unit [x y z w]) and
// returns v. It panics if len(v) < 3.
func (v Vector) Conjugate() vecTypes.Vector {
	v.requireLen("Conjugate", 3)
	v[0] = -v[0]
	v[1] = -v[1]
	v[2] = -v[2]
	return v
}

// Roll returns the rotation about X of the quaternion [x y z w]. It panics if len(v) < 4.
func (v Vector) Roll() float32 {
	v.requireLen("Roll", 4)
	return math32.Atan2(v[3]*v[0]+v[1]*v[2], 0.5-v[0]*v[0]-v[1]*v[1])
}

// Pitch returns the rotation about Y of the quaternion [x y z w], with the poles and the NaN of Quaternion.Pitch. It panics if len(v) < 4.
func (v Vector) Pitch() float32 {
	v.requireLen("Pitch", 4)
	return pitchOf(v[0], v[1], v[2], v[3])
}

// Yaw returns the rotation about Z of the quaternion [x y z w]. It panics if len(v) < 4.
func (v Vector) Yaw() float32 {
	v.requireLen("Yaw", 4)
	return math32.Atan2(v[0]*v[1]+v[3]*v[2], 0.5-v[1]*v[1]-v[2]*v[2])
}

// Product sets a to the Hamilton product a*b of quaternions in [x y z w] layout, in place, and
// returns a. It panics if len(a) < 4.
func (a Vector) Product(b vecTypes.Quaternion) vecTypes.Vector {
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

// Slerp spherically interpolates v in place towards v1 by fraction time (0 gives v, 1 gives v1),
// taking the shortest arc by negating v1 when v·v1 < 0; spin adds that many half-turns (multiples
// of pi) to the angle. Falls back to linear weights when the vectors are nearly parallel. Returns
// v.
func (v Vector) Slerp(v1 vecTypes.Vector, time, spin float32) vecTypes.Vector {
	other := v1.View().(Vector)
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

	for i := range v {
		v[i] = k1*v[i] + k2*other[i]
	}
	return v
}

// SlerpLong is Slerp without the shortest-arc flip: v is interpolated in place towards v1 along
// the arc of angle acos(v·v1), which is the long way round when v·v1 < 0. Nearly opposite unit vectors keep a unit result;
// parallel ones, and exactly opposite ones (the plane of the arc is undefined), get linear weights, so exactly opposite
// vectors give the zero vector at time 0.5. Returns v.
func (v Vector) SlerpLong(v1 vecTypes.Vector, time, spin float32) vecTypes.Vector {
	other := v1.View().(Vector)
	cosA := v.Dot(v1)
	if cosA < 0 {
		slerpLongObtuse(v, other, cosA, time, spin)
		return v
	}
	k1, k2 := slerpLongWeights(cosA, time, spin)

	for i := range v {
		v[i] = k1*v[i] + k2*other[i]
	}
	return v
}

// Multiply multiplies v element-wise by v1 (Hadamard product) in place and returns v. v1 must be
// at least as long as v.
func (v Vector) Multiply(v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.ElemMul(v, v, other, []int{len(v)}, []int{1}, []int{1}, []int{1})
	return v
}

// Dot returns the dot product of v and v1 over len(v) elements; v1 must be at least as long. An
// empty v gives 0.
func (v Vector) Dot(v1 vecTypes.Vector) float32 {
	if len(v) == 0 {
		return 0
	}
	other := v1.View().(Vector)
	return fp32.Dot(v, other, 1, 1, len(v))
}

// Cross overwrites the first three elements of v with the cross product v × v1 and returns v. It
// panics if len(v) < 3; v1 must have at least 3 elements.
func (v Vector) Cross(v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) < 3 {
		panic("vec.Vector.Cross: requires at least 3 dimensions")
	}
	other := v1.View().(Vector)
	t := []float32{v[0], v[1], v[2]}
	v[0] = t[1]*other[2] - t[2]*other[1]
	v[1] = t[2]*other[0] - t[0]*other[2]
	v[2] = t[0]*other[1] - t[1]*other[0]
	return v
}

// Refract2D refracts the direction v in place through a surface with normal n (2D, using the
// first two elements), going from refractive index ni to nt, and returns v and true. On total
// internal reflection it returns v unchanged and false. v and n are expected to be unit length.
func (v Vector) Refract2D(n vecTypes.Vector, ni, nt float32) (vecTypes.Vector, bool) {
	nVec := n.View().(Vector)
	cosV := Vector2D{}
	sinT := Vector2D{}

	NdotV := nVec[0]*v[0] + nVec[1]*v[1]

	var nMult float32
	if NdotV > 0 {
		nMult = ni / nt
	} else {
		nMult = nt / ni
	}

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

// Refract3D is Refract2D for 3D: it refracts v in place using the first three elements of v and
// n, returning v and true, or v unchanged and false on total internal reflection.
func (v Vector) Refract3D(n vecTypes.Vector, ni, nt float32) (vecTypes.Vector, bool) {
	nVec := n.View().(Vector)
	cosV := Vector3D{}
	sinT := Vector3D{}

	NdotV := nVec[0]*v[0] + nVec[1]*v[1] + nVec[2]*v[2]

	var nMult float32
	if NdotV > 0 {
		nMult = ni / nt
	} else {
		nMult = nt / ni
	}
	cosV[0] = nVec[0] * NdotV
	cosV[1] = nVec[1] * NdotV
	cosV[2] = nVec[2] * NdotV
	sinT[0] = (cosV[0] - v[0]) * nMult
	sinT[1] = (cosV[1] - v[1]) * nMult
	sinT[2] = (cosV[2] - v[2]) * nMult
	lenSinT := sinT[0]*sinT[0] + sinT[1]*sinT[1] + sinT[2]*sinT[2]
	if lenSinT >= 1 {
		return v, false
	}
	NdotT := math32.Sqrt(1 - lenSinT)
	if NdotV < 0 {
		NdotT = -NdotT
	}
	v[0] = sinT[0] - nVec[0]*NdotT
	v[1] = sinT[1] - nVec[1]*NdotT
	v[2] = sinT[2] - nVec[2]*NdotT

	return v, true
}

// Reflect replaces v in place with its reflection about the unit normal n, -v + 2(v·n)n, and
// returns v.
func (v Vector) Reflect(n vecTypes.Vector) vecTypes.Vector {
	nVec := n.View().(Vector)
	NdotV := v.Dot(n) * 2
	for i := range v {
		v[i] = -v[i] + NdotV*nVec[i]
	}
	return v
}

// Interpolate linearly interpolates v in place towards v1 by t (0 gives v, 1 gives v1) and
// returns v; v1 is not modified.
func (v Vector) Interpolate(v1 vecTypes.Vector, t float32) vecTypes.Vector {
	other := v1.View().(Vector)
	d := other.Clone().(Vector)
	d.Sub(v)
	return v.MulCAdd(t, d)
}
