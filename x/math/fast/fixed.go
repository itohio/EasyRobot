package fast

import (
	"math"
	"math/bits"
)

// Fixed-point formats. Every value is an int32 so that results feed integer code with no conversion.
type (
	// AngleQ16 is an angle in radians in Q16.16: 1.0 rad = 65536. One quantum is 1.53e-5 rad. Every int32 is a valid angle
	// (+-32768 rad); the index wraps by a mask, so there is no domain limit.
	AngleQ16 = int32
	// Q15 is a value in [-1, 1) with 1.0 = Q15One = 1<<15, the format of every gain in x/math/dsp/noise: a result feeds
	// noise.Scale with no shift. +1.0 is not representable: it is stored as 32767.
	Q15 = int32
	// Q16 is a value in Q16.16: 1.0 = 1<<16, the format of AngleQ16 and of the ExpQ16 and LogQ16 values.
	Q16 = int32
)

const (
	// Q15One is 1.0 in Q15.
	Q15One Q15 = 1 << 15
	// Q16One is 1.0 in Q16.
	Q16One Q16 = 1 << 16
)

// Constants of the integer arithmetic, each the round-to-nearest value of the expression in its comment.
const (
	turnK    = 683565276  // 2^48 / (2 pi 65536): index = angle * turnK * n / 2^48
	log2eQ30 = 1549082005 // log2(e) * 2^30
	ln2Q24   = 11629080   // ln(2) * 2^24
	// expMinQ16 and expMaxQ16 bound ExpQ16: below expMinQ16 the result is under one quantum (0), from expMaxQ16 up it is
	// 2^15 or more (MaxInt32). -ln(2^16) * 2^16 = -726817.498 and 15 ln(2) * 2^16 = 681391.404.
	expMinQ16 = -726817
	expMaxQ16 = 681392
)

// log2 returns log2 of a size, which check has shown to be a power of two.
func log2(n Size) uint { return uint(bits.TrailingZeros32(uint32(n))) }

// TableQ15 returns the table entry nearest to the angle: an error up to pi/n + 3.1e-5 in sin and cos. Cos is the same table a
// quarter period on. It is read-only after construction. The entries are int16 (half the flash of int32) in [-32767, 32767].
type TableQ15 struct {
	t    []int16
	mask int32 // n-1
	q    int32 // n/4, a quarter period in entries
	sh   uint  // 48 - log2(n): the index is angle*turnK >> sh
}

func newTableQ15(n Size) TableQ15 {
	check(n)
	return TableQ15{sinQ15Source(n), int32(n - 1), int32(n / 4), 48 - log2(n)}
}

// NewTableQ15 builds a TableQ15 of n entries; n must be a power of two of 4 or more (SizeError otherwise).
// With -tags fasttables n must also be one of the generated sizes (Size64, Size256, Size1024, Size4096): any other panics with a flashSizeError.
func NewTableQ15(n Size) *TableQ15 { t := newTableQ15(n); return &t }

func (t *TableQ15) index(a AngleQ16) int32 {
	return int32((int64(a)*turnK + 1<<(t.sh-1)) >> t.sh)
}

// Sin returns the sine of a as Q15.
func (t *TableQ15) Sin(a AngleQ16) Q15 { return Q15(t.t[t.index(a)&t.mask]) }

// Cos returns the cosine of a as Q15.
func (t *TableQ15) Cos(a AngleQ16) Q15 { return Q15(t.t[(t.index(a)+t.q)&t.mask]) }

// SinCos returns Sin(a) and Cos(a) for one index computation.
func (t *TableQ15) SinCos(a AngleQ16) (s, c Q15) {
	i := t.index(a)
	return Q15(t.t[i&t.mask]), Q15(t.t[(i+t.q)&t.mask])
}

// LerpQ15 interpolates linearly between the two entries around the angle (the fraction is Q15): an error up to
// (2 pi/n)^2/8 + 6.2e-5 in sin and cos.
type LerpQ15 struct{ TableQ15 }

// NewLerpQ15 builds a LerpQ15 of n entries; n must be a power of two of 4 or more (SizeError otherwise).
// With -tags fasttables n must also be one of the generated sizes (Size64, Size256, Size1024, Size4096): any other panics with a flashSizeError.
func NewLerpQ15(n Size) *LerpQ15 { return &LerpQ15{newTableQ15(n)} }

// at is the entry i plus f (Q15, in [0, 32768)) of the step to the next entry.
func (l *LerpQ15) at(i int32, f int32) Q15 {
	a := Q15(l.t[i&l.mask])
	return a + ((Q15(l.t[(i+1)&l.mask])-a)*f+1<<14)>>15
}

// split returns the entry index below the angle and the fraction above it in Q15.
func (l *LerpQ15) split(a AngleQ16) (i, f int32) {
	y := int64(a) * turnK
	return int32(y >> l.sh), int32(y>>(l.sh-15)) & 0x7FFF
}

// Sin returns the sine of a as Q15.
func (l *LerpQ15) Sin(a AngleQ16) Q15 { i, f := l.split(a); return l.at(i, f) }

// Cos returns the cosine of a as Q15.
func (l *LerpQ15) Cos(a AngleQ16) Q15 { i, f := l.split(a); return l.at(i+l.q, f) }

// SinCos returns Sin(a) and Cos(a) for one index computation.
func (l *LerpQ15) SinCos(a AngleQ16) (s, c Q15) {
	i, f := l.split(a)
	return l.at(i, f), l.at(i+l.q, f)
}

// AnglesQ15 holds the Q15 sine and cosine of start+i*step for i in [0, n), computed once in float64 and rounded:
// a lidar scan or a ray fan reads them every frame with no trig. Sin and Cos are read-only after construction.
type AnglesQ15 struct{ Sin, Cos []Q15 }

// NewAnglesQ15 computes the n angles (radians, as in NewAngles): n is a count, not a table Size (any n of 0 or more; a negative
// n panics in make), and -tags fasttables does not restrict it.
func NewAnglesQ15(n int, start, step float32) *AnglesQ15 {
	a := &AnglesQ15{make([]Q15, n), make([]Q15, n)}
	for i := range a.Sin {
		s, c := math.Sincos(float64(start) + float64(i)*float64(step))
		a.Sin[i], a.Cos[i] = toQ15(s), toQ15(c)
	}
	return a
}

// ExpQ16 is e^x for x in Q16.16 by linear interpolation: x*log2(e) = k+f, 2^f from a table over [0, 1) of n steps (Q30, with
// a Q15 fraction), 2^k by a shift. It is 0 for x < -11.0904 (the result is under one quantum), MaxInt32 from x = 10.3972 (the
// result is 2^15 or more), and read-only after construction.
type ExpQ16 struct {
	t  []uint32 // n+1 entries of 2^(j/n) * 2^30
	sh uint     // 46 - log2(n)
}

// NewExpQ16 builds an ExpQ16 of n entries; n must be a power of two of 4 or more (SizeError otherwise).
// With -tags fasttables n must also be one of the generated sizes (Size64, Size256, Size1024, Size4096): any other panics with a flashSizeError.
func NewExpQ16(n Size) *ExpQ16 {
	check(n)
	return &ExpQ16{expQ30Source(n), 46 - log2(n)}
}

// Call returns e^x as Q16.
func (e *ExpQ16) Call(x Q16) Q16 {
	if x < expMinQ16 {
		return 0
	}
	if x >= expMaxQ16 {
		return math.MaxInt32
	}
	y := int64(x) * log2eQ30 // Q46
	k := int32(y >> 46)
	fr := y & (1<<46 - 1)
	j := fr >> e.sh
	f := fr >> (e.sh - 15) & 0x7FFF
	a := e.t[j]
	v := a + uint32((int64(e.t[j+1]-a)*f+1<<14)>>15) // 2^f in Q30
	if s := 14 - k; s > 0 {
		return Q16((v + 1<<(s-1)) >> s)
	}
	if v >= 1<<31 { // 2^f = 2 exactly at the top of the last cell, k = 14
		return math.MaxInt32
	}
	return Q16(v)
}

// LogQ16 is ln x for x in Q16.16 (an unsigned value, 1.0 = 65536) by linear interpolation: x = 2^e (1+m), ln x = e ln 2 +
// ln(1+m) with ln(1+m) from a table of n steps of the mantissa (Q16, with a Q15 fraction). ln of 0 is MinInt32. It is read-only
// after construction.
type LogQ16 struct {
	t  []uint16 // n+1 entries of ln(1+j/n) * 2^16
	sh uint     // 31 - log2(n)
}

// NewLogQ16 builds a LogQ16 of n entries; n must be a power of two of 4 or more and at most 2^16 (SizeError otherwise).
// With -tags fasttables n must also be one of the generated sizes (Size64, Size256, Size1024, Size4096): any other panics with a flashSizeError.
func NewLogQ16(n Size) *LogQ16 {
	check(n)
	if n > 1<<16 {
		panic(SizeError(n))
	}
	return &LogQ16{logQ16Source(n), 31 - log2(n)}
}

// Call returns ln(x/65536) as Q16, x > 0.
func (l *LogQ16) Call(x uint32) Q16 {
	if x == 0 {
		return math.MinInt32
	}
	e := bits.Len32(x) - 1
	m := x << (31 - e) & 0x7FFFFFFF // the 31 bits below the leading one
	j := m >> l.sh
	f := int32(m>>(l.sh-15)) & 0x7FFF
	a := int32(l.t[j])
	return (int32(e-16)*ln2Q24+1<<7)>>8 + a + ((int32(l.t[j+1])-a)*f+1<<14)>>15
}
