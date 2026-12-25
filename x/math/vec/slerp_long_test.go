package vec

import (
	"math"
	"testing"
)

// slerpLong64 is the interpolation from a to b along the great-circle arc whose angle w is atan2(|p|, a.b), the long way
// round when a.b is negative, p being the part of b perpendicular to a: cos(t w) a + sin(t w) p/|p|, in float64. (acos(a.b)
// is not usable as the reference: for b within 1e-2 of -a the rounding of a float32 a.b alone moves w by 1e-4.)
func slerpLong64(a, b [4]float32, t float64) (out [4]float64) {
	var dot float64
	for i := range a {
		dot += float64(a[i]) * float64(b[i])
	}
	var p [4]float64
	var n float64
	for i := range p {
		p[i] = float64(b[i]) - dot*float64(a[i])
		n += p[i] * p[i]
	}
	n = math.Sqrt(n)
	w := math.Atan2(n, dot)
	for i := range out {
		out[i] = math.Cos(t*w)*float64(a[i]) + math.Sin(t*w)*p[i]/n
	}
	return out
}

// SlerpLong from a to b is the unit quaternion on the long arc, also when b is nearly opposite to a: there acos(a.b) loses
// the angle (a.b rounds to -1 within 1e-7) and the result had a norm of 1.02 at 1e-3 and was the zero vector from 1e-5.
func TestSlerpLongNearOppositeQuaternions(t *testing.T) {
	defer deadline(t)()
	a := [4]float32{0, 0, 0, 1}
	for _, eps := range []float64{0.5, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6} {
		b := [4]float32{float32(eps), 0, 0, -float32(math.Sqrt(1 - eps*eps))}
		for _, tm := range []float64{0.25, 0.5, 0.75} {
			want := slerpLong64(a, b, tm)
			for name, got := range map[string][4]float32{
				"Quaternion": Quaternion(a).SlerpLong(Quaternion(b), float32(tm), 0).(Quaternion),
				"Vector4D":   Vector4D(a).SlerpLong(Vector4D(b), float32(tm), 0).(Vector4D),
				"Vector":     [4]float32(Vector(append([]float32(nil), a[:]...)).SlerpLong(Vector(b[:]), float32(tm), 0).(Vector)),
			} {
				for i := range want {
					if d := math.Abs(float64(got[i]) - want[i]); !(d < 2e-5) {
						t.Fatalf("%s.SlerpLong eps=%g t=%g: %v, want %v", name, eps, tm, got, want)
					}
				}
			}
		}
	}
}
