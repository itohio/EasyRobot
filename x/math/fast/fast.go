// Package fast is table-based float32 trig with no allocation per call.
//
// Table, Lerp and Angles allocate in their constructors only. Trig arguments are radians and should stay under 2^20 in
// magnitude; the error figures below hold for |x| <= 4 pi, and grow with |x| because x*k is rounded to float32 (the result
// is still an entry of the table, never outside [-1, 1], for any x including NaN and Inf). Use the concrete types in a loop:
// a call through an interface costs about twice a lookup.
package fast

import "math"

// Size is the number of entries a table holds for one period of sin: a power of two, 4 or more.
type Size int

// Named table sizes. Each comment gives the maximum error over [-4pi, 4pi] of the nearest table (Table) and of the interpolated one (Lerp).
const (
	// Size64 suits UI, LED and sprite angles. Table sin error <= 4.91e-2, Lerp <= 1.21e-3.
	Size64 Size = 64
	// Size256 suits control loops and gait. Table <= 1.23e-2, Lerp <= 7.54e-5.
	Size256 Size = 256
	// Size1024 suits audio LFOs and ray casts. Table <= 3.07e-3, Lerp <= 4.79e-6.
	Size1024 Size = 1024
	// Size4096 is where Lerp reaches the float32 noise floor. Table <= 7.68e-4, Lerp <= 5.57e-7 (cos 6.06e-7).
	Size4096 Size = 4096
	// SizeDefault is the size to use without a reason for another.
	SizeDefault = Size1024
)

// SizeError is the panic value of a constructor given a size that is not a power of two of 4 or more.
type SizeError Size

// Error returns "fast: size N is not a power of two of 4 or more", for the size N that was refused. It is built without
// fmt.
func (e SizeError) Error() string {
	b := append([]byte(nil), "fast: size "...)
	n := int64(e)
	if n < 0 {
		b = append(b, '-')
		n = -n
	}
	var d [20]byte
	i := len(d)
	for ok := true; ok; ok = n > 0 {
		i--
		d[i] = byte('0' + n%10)
		n /= 10
	}
	b = append(b, d[i:]...)
	return string(append(b, " is not a power of two of 4 or more"...))
}

func check(n Size) {
	if n < 4 || n&(n-1) != 0 {
		panic(SizeError(n))
	}
}

// floor is the largest int32 not above t (for |t| < 2^31; beyond that the result is some int32).
func floor(t float32) int32 {
	i := int32(t)
	if t < float32(i) {
		i--
	}
	return i
}

// Table returns the table entry nearest to the angle: an error up to pi/n in sin and cos.
// Cos is the same table a quarter period on. It is read-only after construction.
type Table struct {
	t    []float32
	mask int32   // n-1
	q    int32   // n/4, a quarter period in entries
	k    float32 // n/2pi, entries per radian
}

func newTable(n Size) Table {
	check(n)
	return Table{sinSource(n), int32(n - 1), int32(n / 4), float32(n) / (2 * math.Pi)}
}

// NewTable builds a Table of n entries; n must be a power of two of 4 or more (SizeError otherwise).
// With -tags fasttables n must also be one of the generated sizes (Size64, Size256, Size1024, Size4096): any other panics with a flashSizeError.
func NewTable(n Size) *Table { t := newTable(n); return &t }

// Sin returns the sine of x, radians.
func (t *Table) Sin(x float32) float32 { return t.t[floor(x*t.k+0.5)&t.mask] }

// Cos returns the cosine of x, radians.
func (t *Table) Cos(x float32) float32 { return t.t[(floor(x*t.k+0.5)+t.q)&t.mask] }

// SinCos returns Sin(x) and Cos(x) for one index computation.
func (t *Table) SinCos(x float32) (s, c float32) {
	i := floor(x*t.k + 0.5)
	return t.t[i&t.mask], t.t[(i+t.q)&t.mask]
}

// Lerp interpolates linearly between the two entries around the angle: an error up to (2 pi/n)^2/8 in sin and cos,
// down to the float32 rounding floor.
type Lerp struct{ Table }

// NewLerp builds a Lerp of n entries; n must be a power of two of 4 or more (SizeError otherwise).
// With -tags fasttables n must also be one of the generated sizes (Size64, Size256, Size1024, Size4096): any other panics with a flashSizeError.
func NewLerp(n Size) *Lerp { return &Lerp{newTable(n)} }

// frac is the part of the entry index y above i. It is in [0, 1) for |x| < 2^20 and every other finite input that
// converts exactly; for NaN, Inf and indexes past int32 it falls back to 0, so the result is the entry i and no more.
func frac(y float32, i int32) float32 {
	f := y - float32(i)
	if !(f >= 0 && f <= 1) {
		return 0
	}
	return f
}

func (l *Lerp) at(i int32, f float32) float32 {
	a := l.t[i&l.mask]
	return a + (l.t[(i+1)&l.mask]-a)*f
}

// Sin returns the sine of x, radians.
func (l *Lerp) Sin(x float32) float32 {
	y := x * l.k
	i := floor(y)
	return l.at(i, frac(y, i))
}

// Cos returns the cosine of x, radians.
func (l *Lerp) Cos(x float32) float32 {
	y := x * l.k
	i := floor(y)
	return l.at(i+l.q, frac(y, i))
}

// SinCos returns Sin(x) and Cos(x) for one index computation.
func (l *Lerp) SinCos(x float32) (s, c float32) {
	y := x * l.k
	i := floor(y)
	f := frac(y, i)
	return l.at(i, f), l.at(i+l.q, f)
}

// Angles holds the sine and cosine of start+i*step for i in [0, n), computed once in float64 and rounded to float32:
// a lidar scan or a ray fan reads them every frame with no trig. Sin and Cos are read-only after construction.
type Angles struct{ Sin, Cos []float32 }

// NewAngles computes the n angles: n is a count, not a table Size (any n of 0 or more; a negative n panics in make), and
// -tags fasttables does not restrict it.
func NewAngles(n int, start, step float32) *Angles {
	a := &Angles{make([]float32, n), make([]float32, n)}
	for i := range a.Sin {
		s, c := math.Sincos(float64(start) + float64(i)*float64(step))
		a.Sin[i], a.Cos[i] = float32(s), float32(c)
	}
	return a
}
