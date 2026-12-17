package fast

import "math"

const (
	ln2   = 0.693147180559945309417
	log2e = 1.44269504088896340736
)

// Exp is e^x by linear interpolation: x*log2(e) = k+f, 2^f from a table over [0, 1) of n steps, 2^k from the exponent field.
// The relative error is under 1.6e-5 at Size64 and 1.18e-6 at Size4096 for x in [-80, 80], down to the float32 rounding of
// x*log2(e). It is read-only after construction.
type Exp struct {
	t []float32 // n+1 entries of 2^(j/n)
	n float32
	m int32 // n-1, the last cell
}

// NewExp builds an Exp of n entries; n must be a power of two of 4 or more (SizeError otherwise).
func NewExp(n Size) *Exp {
	check(n)
	return &Exp{expSource(n), float32(n), int32(n - 1)}
}

// pow2 is 2^k for the float32 exponent range, +Inf above it and 0 below it (no denormals).
func pow2(k int32) float32 {
	if k > 127 {
		return float32(math.Inf(1))
	}
	if k < -126 {
		return 0
	}
	return math.Float32frombits(uint32(k+127) << 23)
}

// Call returns e^x. It is +Inf from x = 128 ln 2 = 88.7228 up, 0 below -126 ln 2 = -87.3365 (the float32 range, no denormal
// results), and NaN for NaN.
func (e *Exp) Call(x float32) float32 {
	if !(x >= -88 && x <= 89) { // outside the range any k would do; this also keeps NaN and Inf out of the conversions
		if x != x {
			return x
		}
		if x > 0 {
			return float32(math.Inf(1))
		}
		return 0
	}
	y := x * log2e
	k := floor(y)
	f := (y - float32(k)) * e.n
	j := int32(f)
	if j > e.m { // y-k rounds up to exactly 1 for a tiny negative x: the last cell, at its far end
		j = e.m
	}
	a := e.t[j]
	return pow2(k) * (a + (e.t[j+1]-a)*(f-float32(j)))
}

// Log is ln x by linear interpolation: x = 2^e (1+m), ln x = e ln 2 + ln(1+m) with ln(1+m) from a table of n steps of the
// 23-bit mantissa, no float arithmetic on the index. The absolute error is under 3.04e-5 at Size64 and 5.18e-7 at Size4096 for
// x in [1e-3, 1e3]. It is read-only after construction.
type Log struct {
	t     []float32 // n+1 entries of ln(1+j/n)
	shift uint32    // 23 - log2(n)
	inv   float32   // 2^-shift
}

// NewLog builds a Log of n entries; n must be a power of two of 4 or more and at most 2^23, the mantissa (SizeError otherwise).
func NewLog(n Size) *Log {
	check(n)
	if n > 1<<23 {
		panic(SizeError(n))
	}
	shift := uint32(23)
	for m := n; m > 1; m >>= 1 {
		shift--
	}
	return &Log{logSource(n), shift, 1 / float32(uint32(1)<<shift)}
}

// Call returns ln x. For 0, a negative number, a denormal, +Inf and NaN it returns float32(math.Log(x)): exact, and slow.
func (l *Log) Call(x float32) float32 {
	b := math.Float32bits(x)
	ex := b >> 23
	if ex == 0 || ex >= 255 {
		return float32(math.Log(float64(x)))
	}
	m := b & 0x7FFFFF
	j := m >> l.shift
	a := l.t[j]
	return float32(int32(ex)-127)*ln2 + a + (l.t[j+1]-a)*(float32(m&(1<<l.shift-1))*l.inv)
}

// expTable returns n+1 entries of 2^(j/n), each computed in float64 and rounded once to float32.
func expTable(n Size) []float32 {
	t := make([]float32, n+1)
	for j := range t {
		t[j] = float32(math.Exp2(float64(j) / float64(n)))
	}
	return t
}

// logTable returns n+1 entries of ln(1+j/n), each computed in float64 and rounded once to float32.
func logTable(n Size) []float32 {
	t := make([]float32, n+1)
	for j := range t {
		t[j] = float32(math.Log1p(float64(j) / float64(n)))
	}
	return t
}
