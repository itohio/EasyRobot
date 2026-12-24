package fast

import (
	"math"
	"math/rand/v2"
	"testing"
)

// The SPEC section 2 maxima for Exp (relative, x in [-80, 80]) and Log (absolute, x in [1e-3, 1e3]), rounded up in the
// third digit, as section 4 makes them thresholds. Both are lerp only. They were measured where the compiler fuses x*y+z
// into one rounding (arm64; see fmaFuses). Where it does not (amd64 without GOAMD64=v3) Exp's two float32 roundings in
// y = x*log2e, y-k cost more, so Exp's bound there is expRelUnfused, and Log over the whole float range needs
// logWholeUnfused as its absolute term; each is the measured maximum on amd64, rounded up in the third digit (measured:
// Exp 1.841e-5, 4.655e-6, 3.828e-6, 3.788e-6; Log whole-range term 3.0045e-5, 2.9996e-6, 2.3099e-6, 2.2209e-6).
var expLogThresholds = []struct {
	n                              Size
	expRel                         float64
	logAbs                         float64
	expRelUnfused, logWholeUnfused float64
}{
	{Size64, 1.59e-5, 3.04e-5, 1.85e-5, 3.04e-5},
	{Size256, 2.08e-6, 2.29e-6, 4.66e-6, 3.00e-6},
	{Size1024, 1.22e-6, 5.95e-7, 3.83e-6, 2.31e-6},
	{Size4096, 1.18e-6, 5.18e-7, 3.79e-6, 2.23e-6},
}

// expBound is Exp's relative bound over [-80, 80] on this build.
func expBound(i int) float64 {
	if fmaFuses {
		return expLogThresholds[i].expRel
	}
	return expLogThresholds[i].expRelUnfused
}

// logWholeBound is the absolute term of Log's bound over the whole float range on this build.
func logWholeBound(i int) float64 {
	if fmaFuses {
		return expLogThresholds[i].logAbs
	}
	return expLogThresholds[i].logWholeUnfused
}

func TestExpAccuracy(t *testing.T) {
	for i, th := range expLogThresholds {
		e := NewExp(th.n)
		var worst, at float64
		for i := 0; i < sweepN; i++ {
			x := float32(-80 + 160*float64(i)/sweepN)
			want := math.Exp(float64(x))
			if r := math.Abs(float64(e.Call(x))-want) / want; !(r <= worst) {
				worst, at = r, float64(x)
			}
		}
		if !(worst <= expBound(i)) {
			t.Errorf("Exp(%d): max relative error %.3e at x = %v over [-80, 80], limit %.3e", th.n, worst, at, expBound(i))
		}
	}
}

func TestLogAccuracy(t *testing.T) {
	for _, th := range expLogThresholds {
		l := NewLog(th.n)
		var worst, at float64
		for i := 0; i < sweepN; i++ {
			x := float32(math.Exp(math.Log(1e-3) + math.Log(1e6)*float64(i)/sweepN))
			want := math.Log(float64(x))
			if d := math.Abs(float64(l.Call(x)) - want); !(d <= worst) {
				worst, at = d, float64(x)
			}
		}
		if !(worst <= th.logAbs) {
			t.Errorf("Log(%d): max absolute error %.3e at x = %v over [1e-3, 1e3], limit %.3e", th.n, worst, at, th.logAbs)
		}
	}
}

// Exp(x) for x just below zero has y-floor(y) round up to exactly 1 in float32: the table index must not run off the end.
// Also exactly e^0 = 1, and x of either sign and any size down to the smallest float32.
func TestExpNearZero(t *testing.T) {
	for _, th := range expLogThresholds {
		e := NewExp(th.n)
		if got := e.Call(0); got != 1 {
			t.Errorf("Exp(%d).Call(0) = %v, want 1", th.n, got)
		}
		for _, x := range []float32{-1e-45, -1e-30, -1e-20, -1e-10, -1e-8, -6e-8, 1e-45, 1e-30, 1e-10, 6e-8, float32(math.Copysign(0, -1))} {
			want := math.Exp(float64(x))
			if r := math.Abs(float64(e.Call(x))-want) / want; !(r <= th.expRel) {
				t.Errorf("Exp(%d).Call(%v) = %v, want %v (relative error %.2e)", th.n, x, e.Call(x), want, r)
			}
		}
		// every float32 exponent below 2^-12 on both sides of zero
		for ex := -149; ex < -12; ex++ {
			x := float32(math.Ldexp(1, ex))
			for _, s := range []float32{x, -x} {
				if r := math.Abs(float64(e.Call(s))-math.Exp(float64(s))) / math.Exp(float64(s)); !(r <= th.expRel) {
					t.Fatalf("Exp(%d).Call(%v) = %v: relative error %.2e", th.n, s, e.Call(s), r)
				}
			}
		}
	}
}

// SPEC 5.4: Exp is +Inf above the float32 range and 0 below it, NaN gives NaN, and no input panics.
func TestExpSpecialValues(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	for _, th := range expLogThresholds {
		e := NewExp(th.n)
		for _, x := range []float32{88.73, 89, 100, 1e10, math.MaxFloat32, inf} {
			if got := e.Call(x); !math.IsInf(float64(got), 1) {
				t.Errorf("Exp(%d).Call(%v) = %v, want +Inf", th.n, x, got)
			}
		}
		for _, x := range []float32{-87.4, -88, -100, -1e10, -math.MaxFloat32, -inf} {
			if got := e.Call(x); got != 0 {
				t.Errorf("Exp(%d).Call(%v) = %v, want 0", th.n, x, got)
			}
		}
		if got := e.Call(nan); got == got {
			t.Errorf("Exp(%d).Call(NaN) = %v, want NaN", th.n, got)
		}
		// The two ends of the finite range keep the accuracy. Past |x| = 80 the float32 rounding of x*log2(e) (half an ulp
		// of a y near 127: 3.8e-6, times ln 2) adds up to 2.7e-6 to the table error, so the limit there is that much wider.
		for _, x := range []float32{88.72, 88.7, 80, -80, -87.3, -87.33} {
			want := math.Exp(float64(x))
			if r := math.Abs(float64(e.Call(x))-want) / want; !(r <= th.expRel+2.7e-6) {
				t.Errorf("Exp(%d).Call(%v) = %v, want %v (relative error %.2e)", th.n, x, e.Call(x), want, r)
			}
		}
	}
}

// SPEC 5.4: Log of 0, a negative, a denormal, Inf or NaN is the exact slow path, math.Log.
func TestLogSpecialValues(t *testing.T) {
	inf, nan := float32(math.Inf(1)), float32(math.NaN())
	for _, th := range expLogThresholds {
		l := NewLog(th.n)
		same := func(x float32) {
			t.Helper()
			want := float32(math.Log(float64(x)))
			got := l.Call(x)
			if got != want && !(got != got && want != want) {
				t.Errorf("Log(%d).Call(%v) = %v, want %v", th.n, x, got, want)
			}
		}
		for _, x := range []float32{0, float32(math.Copysign(0, -1)), -1, -1e-30, -math.MaxFloat32, inf, -inf, nan,
			1e-45, 1e-40, 1.1754942e-38, math.Float32frombits(0x007FFFFF)} {
			same(x)
		}
		if got := l.Call(0); !math.IsInf(float64(got), -1) {
			t.Errorf("Log(%d).Call(0) = %v, want -Inf", th.n, got)
		}
		if got := l.Call(-1); got == got {
			t.Errorf("Log(%d).Call(-1) = %v, want NaN", th.n, got)
		}
		// Exactly representable results: ln 1 = 0, and ln of a power of two is that power times ln 2.
		if got := l.Call(1); got != 0 {
			t.Errorf("Log(%d).Call(1) = %v, want 0", th.n, got)
		}
		for _, p := range []int{-126, -10, -1, 1, 10, 127} {
			x := float32(math.Ldexp(1, p))
			want := float64(p) * math.Ln2
			if d := math.Abs(float64(l.Call(x)) - want); d > 1e-6*math.Abs(want)+1e-9 {
				t.Errorf("Log(%d).Call(2^%d) = %v, want %v", th.n, p, l.Call(x), want)
			}
		}
	}
}

// Outside the sweep range the exponent term grows: Log stays within the table error plus float32 rounding of its sum.
func TestLogOverTheWholeFloatRange(t *testing.T) {
	r := rand.New(rand.NewPCG(1, 2))
	for k, th := range expLogThresholds {
		l := NewLog(th.n)
		for i := 0; i < 500000; i++ {
			x := math.Float32frombits(0x00800000 + r.Uint32N(0x7F800000-0x00800000)) // every normal positive float32
			want := math.Log(float64(x))
			if d := math.Abs(float64(l.Call(x)) - want); d > logWholeBound(k)+1.3e-7*math.Abs(want) {
				t.Fatalf("Log(%d).Call(%v) = %v, want %v (error %.2e)", th.n, x, l.Call(x), want, d)
			}
		}
	}
}

// No bit pattern panics or runs off the table, and Exp never returns a negative number.
func TestExpLogAnyBitPattern(t *testing.T) {
	r := rand.New(rand.NewPCG(3, 4))
	e, l := NewExp(Size64), NewLog(Size64)
	for i := 0; i < 2000000; i++ {
		x := math.Float32frombits(r.Uint32())
		if y := e.Call(x); y < 0 {
			t.Fatalf("Exp.Call(%v) = %v", x, y)
		}
		l.Call(x)
	}
}

func TestExpLogRoundTrip(t *testing.T) {
	e, l := NewExp(Size1024), NewLog(Size1024)
	for i := 0; i < 100000; i++ {
		x := float32(-20 + 40*float64(i)/100000)
		if d := math.Abs(float64(l.Call(e.Call(x)) - x)); d > 1e-5 {
			t.Fatalf("Log(Exp(%v)) = %v", x, l.Call(e.Call(x)))
		}
	}
}

// SPEC 5.1 and 5.2: no allocation per call; the constructors hold the allocation (the object and its table, nothing else).
func TestExpLogAllocs(t *testing.T) {
	e, l := NewExp(256), NewLog(256)
	for name, f := range map[string]func(){
		"Exp": func() { sink += e.Call(1.5) + e.Call(-70) + e.Call(1e3) + e.Call(-1e3) },
		"Log": func() { sink += l.Call(1.5) + l.Call(1e-30) + l.Call(1e-45) + l.Call(-1) },
	} {
		if a := testing.AllocsPerRun(100, f); a != 0 {
			t.Errorf("%s: %v allocations per call, want 0", name, a)
		}
	}
	for name, f := range map[string]func(){
		"NewExp": func() { _ = NewExp(256) },
		"NewLog": func() { _ = NewLog(256) },
	} {
		if a := testing.AllocsPerRun(20, f); a < minNewAllocs || a > 2 {
			t.Errorf("%s: %v allocations, want 1 or 2 (the object and its table, nothing else)", name, a)
		}
	}
}

// The same size rule as Table and Lerp; Log also refuses a table finer than the 23 mantissa bits.
func TestExpLogSizeMustBeAPowerOfTwo(t *testing.T) {
	panics := func(f func()) (p bool) {
		defer func() { p = recover() != nil }()
		f()
		return
	}
	for _, n := range []Size{-4, 0, 1, 2, 3, 6, 100, 1000, 4097} {
		if !panics(func() { NewExp(n) }) {
			t.Errorf("NewExp(%d) did not panic", n)
		}
		if !panics(func() { NewLog(n) }) {
			t.Errorf("NewLog(%d) did not panic", n)
		}
	}
	for _, n := range []Size{4, 8, 64, 512, 1 << 16} {
		if !hasTable(n) {
			continue
		}
		if panics(func() { NewExp(n) }) || panics(func() { NewLog(n) }) {
			t.Errorf("size %d panicked", n)
		}
	}
	if !panics(func() { NewLog(1 << 24) }) {
		t.Errorf("NewLog(1<<24) did not panic: the table is finer than the mantissa")
	}
}

func BenchmarkMathExp(b *testing.B) {
	var s float32
	for i := 0; i < b.N; i++ {
		s += float32(math.Exp(float64(xs[i&1023])))
	}
	sink = s
}

func BenchmarkMathLog(b *testing.B) {
	var s float32
	for i := 0; i < b.N; i++ {
		s += float32(math.Log(float64(lx[i&1023])))
	}
	sink = s
}

func BenchmarkExp1024(b *testing.B) {
	e := NewExp(Size1024)
	var s float32
	for i := 0; i < b.N; i++ {
		s += e.Call(xs[i&1023])
	}
	sink = s
}

func BenchmarkLog1024(b *testing.B) {
	l := NewLog(Size1024)
	var s float32
	for i := 0; i < b.N; i++ {
		s += l.Call(lx[i&1023])
	}
	sink = s
}

var lx [1024]float32 // positive floats in [1e-3, 1e3), log-spaced

func init() {
	for i := range lx {
		lx[i] = float32(math.Exp(math.Log(1e-3) + math.Log(1e6)*float64(i)/1024))
	}
}
