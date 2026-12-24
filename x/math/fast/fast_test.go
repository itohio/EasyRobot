package fast

import (
	"math"
	"testing"
)

var sink float32

// sweepN is the number of points of the accuracy sweep; the points are the ones the thresholds were measured on.
const sweepN = 1 << 22

// fmaFuses reports whether this build rounds x*y+z once (a fused multiply-add: arm64, and amd64 built with GOAMD64=v3)
// rather than twice. The Lerp and Exp evaluators are written as x*y+z, so their float32 error differs between the two.
var fmaFuses = fusesMulAdd(1+1.0/4096, -(1 + 1.0/2048))

// fusesMulAdd is a*a+c for values a*a = 1 + 2^-11 + 2^-24 exactly: one rounding keeps the 2^-24, two round it away. The
// arguments are parameters, so the compiler cannot fold the expression into an exact constant.
//
//go:noinline
func fusesMulAdd(a, c float32) bool { return a*a+c != 0 }

// thresholds are the SPEC section 4 maxima: the measured maximum of the sweep, rounded up in the third digit. They hold
// where fmaFuses; see thresholdsUnfused.
// The SPEC's section 2 lists the sin rows; the cos rows differ only for Lerp at 4096 (6.058e-7).
var thresholds = []accuracyBound{
	{Size64, 4.91e-2, 4.91e-2, 1.21e-3, 1.21e-3},
	{Size256, 1.23e-2, 1.23e-2, 7.54e-5, 7.54e-5},
	{Size1024, 3.07e-3, 3.07e-3, 4.79e-6, 4.79e-6},
	{Size4096, 7.68e-4, 7.68e-4, 5.57e-7, 6.06e-7},
}

// thresholdsUnfused are the same bounds where the multiply-add is not fused (amd64 without GOAMD64=v3): only Lerp at 1024
// and 4096 differ, each the measured amd64 maximum rounded up in the third digit (measured: 1024 sin 4.811e-6, cos 4.818e-6;
// 4096 sin 8.791e-7, cos 9.098e-7). The Table rows and the small sizes measure the same on both.
var thresholdsUnfused = []accuracyBound{
	{Size64, 4.91e-2, 4.91e-2, 1.21e-3, 1.21e-3},
	{Size256, 1.23e-2, 1.23e-2, 7.54e-5, 7.54e-5},
	{Size1024, 3.07e-3, 3.07e-3, 4.82e-6, 4.82e-6},
	{Size4096, 7.68e-4, 7.68e-4, 8.80e-7, 9.10e-7},
}

type accuracyBound struct {
	n                Size
	tabSin, tabCos   float64
	lerpSin, lerpCos float64
}

func accuracyThresholds() []accuracyBound {
	if fmaFuses {
		return thresholds
	}
	return thresholdsUnfused
}

func TestAccuracy(t *testing.T) {
	type obj struct {
		sin, cos func(float32) float32
		max      [2]float64 // sin, cos
		limit    [2]float64
		name     string
	}
	var os []*obj
	for _, th := range accuracyThresholds() {
		tb, lp := NewTable(th.n), NewLerp(th.n)
		os = append(os,
			&obj{tb.Sin, tb.Cos, [2]float64{}, [2]float64{th.tabSin, th.tabCos}, "Table"},
			&obj{lp.Sin, lp.Cos, [2]float64{}, [2]float64{th.lerpSin, th.lerpCos}, "Lerp"})
		os[len(os)-2].name += itoa(int(th.n))
		os[len(os)-1].name += itoa(int(th.n))
	}
	for i := 0; i < sweepN; i++ {
		x := float32(-4*math.Pi + 8*math.Pi*float64(i)/sweepN)
		ws, wc := math.Sincos(float64(x))
		for _, o := range os {
			o.max[0] = math.Max(o.max[0], math.Abs(float64(o.sin(x))-ws))
			o.max[1] = math.Max(o.max[1], math.Abs(float64(o.cos(x))-wc))
		}
	}
	for _, o := range os {
		for k, fn := range []string{"Sin", "Cos"} {
			if !(o.max[k] <= o.limit[k]) {
				t.Errorf("%s.%s: max error %.3e over [-4pi, 4pi], limit %.3e", o.name, fn, o.max[k], o.limit[k])
			}
		}
	}
}

func itoa(n int) string {
	s := ""
	for ; n > 0; n /= 10 {
		s = string(rune('0'+n%10)) + s
	}
	return s
}

// SinCos must be Sin and Cos, bit for bit, and the outputs stay in [-1, 1].
func TestSinCosConsistent(t *testing.T) {
	for _, n := range []Size{Size64, Size256, Size1024, Size4096} {
		tb, lp := NewTable(n), NewLerp(n)
		for i := 0; i < 200000; i++ {
			x := float32(-40 + 80*float64(i)/200000)
			for name, f := range map[string]func(float32) (float32, float32){"Table": tb.SinCos, "Lerp": lp.SinCos} {
				s, c := f(x)
				var ws, wc float32
				if name == "Table" {
					ws, wc = tb.Sin(x), tb.Cos(x)
				} else {
					ws, wc = lp.Sin(x), lp.Cos(x)
				}
				if s != ws || c != wc {
					t.Fatalf("%s%d SinCos(%v) = %v, %v; Sin, Cos = %v, %v", name, n, x, s, c, ws, wc)
				}
				if !(s >= -1 && s <= 1 && c >= -1 && c <= 1) {
					t.Fatalf("%s%d SinCos(%v) = %v, %v: outside [-1, 1]", name, n, x, s, c)
				}
			}
		}
	}
}

// SPEC 5.5: Cos is Sin a quarter period on. For Table this is entry for entry: at the grid point j, Cos is the entry
// Sin reads at grid point j+n/4. For Lerp, at the middle of cell j, the same within rounding of the fraction.
func TestCosIsSinQuarterPeriodOn(t *testing.T) {
	for _, n := range []Size{Size64, Size256, Size1024, Size4096} {
		tb, lp := NewTable(n), NewLerp(n)
		q := int(n) / 4
		at := func(j int, off float64) float32 { return float32((float64(j) + off) * 2 * math.Pi / float64(n)) }
		for j := 0; j < int(n); j++ {
			if got, want := tb.Cos(at(j, 0)), tb.Sin(at(j+q, 0)); got != want {
				t.Fatalf("Table%d: Cos at grid point %d = %v, Sin a quarter period on = %v", n, j, got, want)
			}
			if got, want := lp.Cos(at(j, 0.5)), lp.Sin(at(j+q, 0.5)); math.Abs(float64(got-want)) > 1e-6 {
				t.Fatalf("Lerp%d: Cos at cell %d = %v, Sin a quarter period on = %v", n, j, got, want)
			}
		}
	}
}

// Angles holds sin and cos of start+i*step, to float32 rounding of the float64 value (SPEC section 4: 6e-8).
func TestAngles(t *testing.T) {
	for _, c := range []struct {
		n           int
		start, step float32
	}{{360, 0, 0.0174533}, {1024, -3.14159, 0.006136}, {64, 100, 0.31}, {1, 2, 1}, {0, 0, 1}} {
		a := NewAngles(c.n, c.start, c.step)
		if len(a.Sin) != c.n || len(a.Cos) != c.n {
			t.Fatalf("NewAngles(%d): lengths %d, %d", c.n, len(a.Sin), len(a.Cos))
		}
		for i := 0; i < c.n; i++ {
			ws, wc := math.Sincos(float64(c.start) + float64(i)*float64(c.step))
			if d := math.Abs(float64(a.Sin[i]) - ws); d > 6e-8 {
				t.Fatalf("Angles(%d, %v, %v).Sin[%d] = %v, want %v (error %.2e)", c.n, c.start, c.step, i, a.Sin[i], ws, d)
			}
			if d := math.Abs(float64(a.Cos[i]) - wc); d > 6e-8 {
				t.Fatalf("Angles(%d, %v, %v).Cos[%d] = %v, want %v (error %.2e)", c.n, c.start, c.step, i, a.Cos[i], wc, d)
			}
		}
	}
}

// SPEC 5.4: outside |x| < 2^20, and for NaN and Inf, the result is an entry of the table: no panic, never outside [-1, 1].
func TestOutsideTheDomain(t *testing.T) {
	big := float32(1 << 20)
	xs := []float32{big, -big, 1e10, -1e10, 1e30, -1e30, math.MaxFloat32, -math.MaxFloat32,
		float32(math.Inf(1)), float32(math.Inf(-1)), float32(math.NaN())}
	for _, n := range []Size{Size64, Size1024, Size4096} {
		tb, lp := NewTable(n), NewLerp(n)
		for _, x := range xs {
			for name, f := range map[string]func(float32) (float32, float32){"Table": tb.SinCos, "Lerp": lp.SinCos} {
				s, c := f(x)
				if !(s >= -1 && s <= 1 && c >= -1 && c <= 1) {
					t.Errorf("%s%d.SinCos(%v) = %v, %v: outside [-1, 1]", name, n, x, s, c)
				}
			}
		}
	}
}

// The constructors accept a power of two of 4 or more and panic on any other size (SPEC section 2).
func TestSizeMustBeAPowerOfTwo(t *testing.T) {
	panics := func(f func()) (p bool) {
		defer func() { p = recover() != nil }()
		f()
		return
	}
	for _, n := range []Size{-4, 0, 1, 2, 3, 6, 100, 1000, 4097} {
		if !panics(func() { NewTable(n) }) {
			t.Errorf("NewTable(%d) did not panic", n)
		}
		if !panics(func() { NewLerp(n) }) {
			t.Errorf("NewLerp(%d) did not panic", n)
		}
	}
	for _, n := range []Size{4, 8, 64, 512, 1 << 16} {
		if !hasTable(n) {
			continue
		}
		if panics(func() { NewTable(n) }) || panics(func() { NewLerp(n) }) {
			t.Errorf("size %d panicked", n)
		}
	}
}

// SPEC 5.1 and 5.2: no allocation per call, and the constructors are where the allocation is.
func TestAllocs(t *testing.T) {
	tb, lp, an := NewTable(256), NewLerp(256), NewAngles(256, 0, 0.1)
	for name, f := range map[string]func(){
		"Table":  func() { s, c := tb.SinCos(1.5); sink += s + c + tb.Sin(2) + tb.Cos(3) },
		"Lerp":   func() { s, c := lp.SinCos(1.5); sink += s + c + lp.Sin(2) + lp.Cos(3) },
		"Angles": func() { sink += an.Sin[7] + an.Cos[9] },
	} {
		if a := testing.AllocsPerRun(100, f); a != 0 {
			t.Errorf("%s: %v allocations per call, want 0", name, a)
		}
	}
	for name, f := range map[string]func(){
		"NewTable":  func() { _ = NewTable(256) },
		"NewLerp":   func() { _ = NewLerp(256) },
		"NewAngles": func() { _ = NewAngles(256, 0, 0.1) },
	} {
		if a := testing.AllocsPerRun(20, f); a < minNewAllocs || a > 3 {
			t.Errorf("%s: %v allocations, want 1 to 3 (the object and its tables, nothing else)", name, a)
		}
	}
}

var xs [1024]float32 // radians in [-12, 12)

func init() {
	for i := range xs {
		xs[i] = float32(-12 + 24*float64(i)/1024)
	}
}

func BenchmarkBase(b *testing.B) { // loop overhead
	var s float32
	for i := 0; i < b.N; i++ {
		s += xs[i&1023]
	}
	sink = s
}

func BenchmarkMathSin(b *testing.B) {
	var s float32
	for i := 0; i < b.N; i++ {
		s += float32(math.Sin(float64(xs[i&1023])))
	}
	sink = s
}

func BenchmarkMathSincos(b *testing.B) {
	var s float32
	for i := 0; i < b.N; i++ {
		a, c := math.Sincos(float64(xs[i&1023]))
		s += float32(a + c)
	}
	sink = s
}

func BenchmarkTableSin1024(b *testing.B) {
	t := NewTable(Size1024)
	var s float32
	for i := 0; i < b.N; i++ {
		s += t.Sin(xs[i&1023])
	}
	sink = s
}

func BenchmarkTableSinCos1024(b *testing.B) {
	t := NewTable(Size1024)
	var s float32
	for i := 0; i < b.N; i++ {
		a, c := t.SinCos(xs[i&1023])
		s += a + c
	}
	sink = s
}

func BenchmarkLerpSin1024(b *testing.B) {
	l := NewLerp(Size1024)
	var s float32
	for i := 0; i < b.N; i++ {
		s += l.Sin(xs[i&1023])
	}
	sink = s
}

func BenchmarkLerpSinCos1024(b *testing.B) {
	l := NewLerp(Size1024)
	var s float32
	for i := 0; i < b.N; i++ {
		a, c := l.SinCos(xs[i&1023])
		s += a + c
	}
	sink = s
}

func BenchmarkAngles1024(b *testing.B) {
	a := NewAngles(1024, 0, 0.01)
	var s float32
	for i := 0; i < b.N; i++ {
		s += a.Sin[i&1023] + a.Cos[i&1023]
	}
	sink = s
}
