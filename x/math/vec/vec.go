// Generated code. DO NOT EDIT

package vec

import (
	"strconv"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math"
	"github.com/itohio/EasyRobot/x/math/primitive/fp32"
	vecTypes "github.com/itohio/EasyRobot/x/math/vec/types"
)

var _ vecTypes.Vector = (Vector)(nil)

type Vector []float32

func New(size int) Vector {
	return make(Vector, size)
}

func NewFrom(v ...float32) Vector {
	return v[:]
}

func (v Vector) Len() int {
	return len(v)
}

func (v Vector) Release() {
}

func (v Vector) View() vecTypes.Vector {
	return Vector(v[:])
}

func (v Vector) Sum() float32 {
	if len(v) == 0 {
		return 0
	}
	return fp32.Sum(v, len(v), 1)
}

func (v Vector) Slice(start, end int) vecTypes.Vector {
	if end < 0 {
		end = len(v)
	}
	return v[start:end]
}

func (v Vector) XY() (float32, float32) {
	return v[0], v[1]
}

func (v Vector) XYZ() (float32, float32, float32) {
	return v[0], v[1], v[2]
}

func (v Vector) XYZW() (float32, float32, float32, float32) {
	return v[0], v[1], v[2], v[3]
}

func (v Vector) SumSqr() float32 {
	if len(v) == 0 {
		return 0
	}
	return fp32.SqrSum(v, len(v), 1)
}

func (v Vector) Magnitude() float32 {
	return math32.Sqrt(v.SumSqr())
}

func (v Vector) DistanceSqr(v1 vecTypes.Vector) float32 {
	other := v1.View().(Vector)
	clone := v.Clone().(Vector)
	clone.Sub(other)
	return clone.SumSqr()
}

func (v Vector) Distance(v1 vecTypes.Vector) float32 {
	return math32.Sqrt(v.DistanceSqr(v1))
}

func (v Vector) Clone() vecTypes.Vector {
	if v == nil {
		return nil
	}

	clone := make(Vector, len(v))
	copy(clone, v)
	return clone
}

func (v Vector) CopyFrom(start int, v1 vecTypes.Vector) vecTypes.Vector {
	src := v1.View().(Vector)
	copy(v, src[start:])
	return v
}

func (v Vector) CopyTo(start int, v1 vecTypes.Vector) vecTypes.Vector {
	dst := v1.View().(Vector)
	copy(dst, v[start:])
	return v1
}

func (v Vector) Clamp(min, max vecTypes.Vector) vecTypes.Vector {
	minVec := min.View().(Vector)
	maxVec := max.View().(Vector)
	for i := range v {
		v[i] = math.Clamp(v[i], minVec[i], maxVec[i])
	}
	return v
}

func (v Vector) FillC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	for i := range v {
		v[i] = c
	}
	return v
}

func (v Vector) Neg() vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.Scal(v, 1, len(v), -1.0)
	return v
}

func (v Vector) Add(v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), 1.0)
	return v
}

func (v Vector) AddC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.SumArrInPlace(v, c, len(v))
	return v
}

func (v Vector) Sub(v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), -1.0)
	return v
}

func (v Vector) SubC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.DiffArrInPlace(v, c, len(v))
	return v
}

func (v Vector) MulC(c float32) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	fp32.Scal(v, 1, len(v), c)
	return v
}

func (v Vector) MulCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), c)
	return v
}

func (v Vector) MulCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.Axpy(v, other, 1, 1, len(v), -c)
	return v
}

func (v Vector) DivC(c float32) vecTypes.Vector {
	if len(v) == 0 || c == 0 {
		return v
	}
	fp32.Scal(v, 1, len(v), 1.0/c)
	return v
}

func (v Vector) DivCAdd(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.View().(Vector)
	for i := range v {
		v[i] += other[i] / c
	}
	return v
}

func (v Vector) DivCSub(c float32, v1 vecTypes.Vector) vecTypes.Vector {
	other := v1.View().(Vector)
	for i := range v {
		v[i] -= other[i] / c
	}
	return v
}

func (v Vector) Normal() vecTypes.Vector {
	d := v.Magnitude()
	return v.DivC(d)
}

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

func (v Vector) Axis() vecTypes.Vector {
	v.requireLen("Axis", 3)
	return v[:3]
}

func (v Vector) Theta() float32 {
	v.requireLen("Theta", 4)
	return v[3]
}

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

// Pitch returns the rotation about Y of the quaternion [x y z w]. It panics if len(v) < 4.
func (v Vector) Pitch() float32 {
	v.requireLen("Pitch", 4)
	return math32.Asin(-2.0 * (v[0]*v[2] - v[3]*v[1]))
}

// Yaw returns the rotation about Z of the quaternion [x y z w]. It panics if len(v) < 4.
func (v Vector) Yaw() float32 {
	v.requireLen("Yaw", 4)
	return math32.Atan2(v[0]*v[1]+v[3]*v[2], 0.5-v[1]*v[1]-v[2]*v[2])
}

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

func (v Vector) SlerpLong(v1 vecTypes.Vector, time, spin float32) vecTypes.Vector {
	other := v1.View().(Vector)
	const slerpEpsilon = 1.0e-10
	var (
		k1, k2     float32
		angle      float32
		angleSpin  float32
		sinA, cosA float32
	)

	cosA = v.Dot(v1)

	if 1-math32.Abs(cosA) < slerpEpsilon {
		k1 = 1 - time
		k2 = time
	} else {
		angle = math32.Acos(cosA)
		sinA = math32.Sin(angle)
		angleSpin = angle + spin*math32.Pi
		k1 = math32.Sin(angle-time*angleSpin) / sinA
		k2 = math32.Sin(time*angleSpin) / sinA
	}

	for i := range v {
		v[i] = k1*v[i] + k2*other[i]
	}
	return v
}

func (v Vector) Multiply(v1 vecTypes.Vector) vecTypes.Vector {
	if len(v) == 0 {
		return v
	}
	other := v1.View().(Vector)
	fp32.ElemMul(v, v, other, []int{len(v)}, []int{1}, []int{1}, []int{1})
	return v
}

func (v Vector) Dot(v1 vecTypes.Vector) float32 {
	if len(v) == 0 {
		return 0
	}
	other := v1.View().(Vector)
	return fp32.Dot(v, other, 1, 1, len(v))
}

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

func (v Vector) Reflect(n vecTypes.Vector) vecTypes.Vector {
	nVec := n.View().(Vector)
	NdotV := v.Dot(n) * 2
	for i := range v {
		v[i] = -v[i] + NdotV*nVec[i]
	}
	return v
}

func (v Vector) Interpolate(v1 vecTypes.Vector, t float32) vecTypes.Vector {
	other := v1.View().(Vector)
	d := other.Clone().(Vector)
	d.Sub(v)
	return v.MulCAdd(t, d)
}
