package fast

import (
	"math"
	"testing"
)

var fsizes = []Size{Size64, Size256, Size1024, Size4096}

// fixedThresholds are the SPEC section 2 fixed-point maxima: the measured maximum of the sweep, rounded up to two significant
// digits. Trig and log are absolute errors in real units; ExpQ16 is relative for x >= 0 and absolute in result quanta for x < 0.
var fixedThresholds = map[Size]struct{ tab, lerp, expRel, expAbs, log float64 }{
	Size64:   {5.0e-2, 1.3e-3, 2.2e-5, 1.5, 4.6e-5},
	Size256:  {1.3e-2, 1.1e-4, 8.4e-6, 1.0, 2.3e-5},
	Size1024: {3.1e-3, 5.0e-5, 7.6e-6, 1.0, 2.3e-5},
	Size4096: {8.0e-4, 5.0e-5, 7.6e-6, 1.0, 2.2e-5},
}

const (
	fixedAngleLim = 823549 // 4 pi in Q16.16, rounded down
	expMinX       = -726817
	expMaxX       = 681392
)

// angleSweep calls f for every int32 angle in [-4 pi, 4 pi] and for 2^22 angles strided over the whole int32 range.
func angleSweep(f func(a int32)) {
	for a := int32(-fixedAngleLim); a <= fixedAngleLim; a++ {
		f(a)
	}
	for i := int64(0); i < 1<<22; i++ {
		f(int32(int64(math.MinInt32) + i*(1<<32)/(1<<22) + 7))
	}
}

func TestFixedTrigAccuracy(t *testing.T) {
	for _, n := range fsizes {
		tb, lp := NewTableQ15(n), NewLerpQ15(n)
		var m [4]float64
		angleSweep(func(a int32) {
			ws, wc := math.Sincos(float64(a) / 65536)
			ts, tc := tb.SinCos(a)
			ls, lc := lp.SinCos(a)
			for k, d := range [4]float64{float64(ts)/32768 - ws, float64(tc)/32768 - wc, float64(ls)/32768 - ws, float64(lc)/32768 - wc} {
				m[k] = math.Max(m[k], math.Abs(d))
			}
		})
		th := fixedThresholds[n]
		if !(m[0] <= th.tab && m[1] <= th.tab) {
			t.Errorf("TableQ15 %d: max error sin %.4e cos %.4e, limit %.1e", n, m[0], m[1], th.tab)
		}
		if !(m[2] <= th.lerp && m[3] <= th.lerp) {
			t.Errorf("LerpQ15 %d: max error sin %.4e cos %.4e, limit %.1e", n, m[2], m[3], th.lerp)
		}
	}
}

func TestExpQ16Accuracy(t *testing.T) {
	for _, n := range fsizes {
		e := NewExpQ16(n)
		var rel, abs float64
		for x := int32(expMinX - 2); x <= expMaxX+2; x++ {
			want := math.Min(math.Exp(float64(x)/65536)*65536, math.MaxInt32)
			got := float64(e.Call(x))
			if x >= 0 {
				rel = math.Max(rel, math.Abs(got-want)/want)
			} else {
				abs = math.Max(abs, math.Abs(got-want))
			}
		}
		th := fixedThresholds[n]
		if !(rel <= th.expRel) || !(abs <= th.expAbs) {
			t.Errorf("ExpQ16 %d: max relative error %.4e (x >= 0, limit %.1e), max absolute error %.6f quanta (x < 0, limit %.1f)", n, rel, th.expRel, abs, th.expAbs)
		}
	}
}

func TestLogQ16Accuracy(t *testing.T) {
	for _, n := range fsizes {
		l := NewLogQ16(n)
		var mx float64
		visit := func(x uint32) {
			mx = math.Max(mx, math.Abs(float64(l.Call(x))/65536-math.Log(float64(x)/65536)))
		}
		for x := uint32(1); x < 1<<17; x++ {
			visit(x)
		}
		for e := 17; e < 32; e++ {
			lo, w := uint64(1)<<e, uint64(1)<<e
			for i := uint64(0); i < 1<<17; i++ {
				visit(uint32(lo + i*w/(1<<17)))
			}
			visit(uint32(lo + w - 1))
		}
		if th := fixedThresholds[n].log; !(mx <= th) {
			t.Errorf("LogQ16 %d: max absolute error %.4e, limit %.1e", n, mx, th)
		}
	}
}

// SinCos is Sin and Cos bit for bit, outputs stay in [-32767, 32767], for every angle of the sweep stride, including both ends of int32.
func TestFixedSinCosConsistentAndInRange(t *testing.T) {
	for _, n := range fsizes {
		tb, lp := NewTableQ15(n), NewLerpQ15(n)
		check := func(a int32) {
			ts, tc := tb.SinCos(a)
			ls, lc := lp.SinCos(a)
			if ts != tb.Sin(a) || tc != tb.Cos(a) || ls != lp.Sin(a) || lc != lp.Cos(a) {
				t.Fatalf("size %d angle %d: SinCos differs from Sin, Cos", n, a)
			}
			for _, v := range [...]int32{ts, tc, ls, lc} {
				if v < -32767 || v > 32767 {
					t.Fatalf("size %d angle %d: %d outside [-32767, 32767]", n, a, v)
				}
			}
		}
		for a := int32(-fixedAngleLim); a <= fixedAngleLim; a += 7 {
			check(a)
		}
		for _, a := range []int32{math.MinInt32, math.MinInt32 + 1, -1, 0, 1, math.MaxInt32 - 1, math.MaxInt32} {
			check(a)
		}
	}
}

// Landmarks: sin 0 = 0, cos 0 = 32767 (1.0 is stored as 32767), sin and cos at pi/2 (102943 quanta) and pi, at every size.
func TestFixedTrigLandmarks(t *testing.T) {
	for _, n := range fsizes {
		for name, s := range map[string]func(int32) (int32, int32){"Table": NewTableQ15(n).SinCos, "Lerp": NewLerpQ15(n).SinCos} {
			if si, c := s(0); si != 0 || c != 32767 {
				t.Errorf("%s%d at 0: sin %d cos %d, want 0 and 32767", name, n, si, c)
			}
			if si, c := s(102943); si < 32766 || si > 32767 || c < -3 || c > 3 {
				t.Errorf("%s%d at pi/2: sin %d cos %d, want 32767 and 0", name, n, si, c)
			}
			if si, c := s(205887); si < -4 || si > 4 || c > -32766 {
				t.Errorf("%s%d at pi: sin %d cos %d, want 0 and -32767", name, n, si, c)
			}
		}
	}
}

// Saturation (SPEC section 1): ExpQ16 is 0 below -11.0904 and MaxInt32 from 10.3972; it is monotone and never negative in between.
func TestExpQ16Saturation(t *testing.T) {
	for _, n := range fsizes {
		e := NewExpQ16(n)
		for _, x := range []int32{math.MinInt32, -1 << 30, -726818, -726817 - 1000} {
			if got := e.Call(x); got != 0 {
				t.Errorf("ExpQ16 %d (%d) = %d, want 0", n, x, got)
			}
		}
		for _, x := range []int32{expMaxX, expMaxX + 1, 1 << 20, math.MaxInt32} {
			if got := e.Call(x); got != math.MaxInt32 {
				t.Errorf("ExpQ16 %d (%d) = %d, want MaxInt32", n, x, got)
			}
		}
		if got := e.Call(0); got != 65536 {
			t.Errorf("ExpQ16 %d (0) = %d, want 65536", n, got)
		}
		prev := int32(0)
		for x := int32(expMinX); x < expMaxX; x++ {
			got := e.Call(x)
			if got < prev || got < 0 {
				t.Fatalf("ExpQ16 %d (%d) = %d after %d: not monotone or negative", n, x, got, prev)
			}
			prev = got
		}
		if prev < 2147000000 {
			t.Errorf("ExpQ16 %d reaches only %d just below the saturation point", n, prev)
		}
	}
}

// ln of 0 is MinInt32; ln 1.0 = 0; ln of the largest and smallest argument.
func TestLogQ16Special(t *testing.T) {
	for _, n := range fsizes {
		l := NewLogQ16(n)
		if got := l.Call(0); got != math.MinInt32 {
			t.Errorf("LogQ16 %d (0) = %d, want MinInt32", n, got)
		}
		if got := l.Call(65536); got != 0 {
			t.Errorf("LogQ16 %d (1.0) = %d, want 0", n, got)
		}
		if got, want := l.Call(1), int32(-726817); got < want-2 || got > want+2 {
			t.Errorf("LogQ16 %d (2^-16) = %d, want %d +-2", n, got, want)
		}
		if got, want := l.Call(math.MaxUint32), int32(726817); got < want-2 || got > want+2 {
			t.Errorf("LogQ16 %d (max) = %d, want %d +-2", n, got, want)
		}
	}
}

// Exp of Log returns the argument within 1e-4 relative, for arguments from 1.0 to 30000.
func TestExpLogQ16RoundTrip(t *testing.T) {
	e, l := NewExpQ16(Size1024), NewLogQ16(Size1024)
	for x := uint32(65536); x < 30000*65536; x += 4099 {
		got := float64(e.Call(l.Call(x)))
		if math.Abs(got-float64(x)) > 1e-4*float64(x) {
			t.Fatalf("ExpQ16(LogQ16(%d)) = %v", x, got)
		}
	}
}

// AnglesQ15 is within one of the correctly rounded Q15 value, which is saturated at +-32767.
func TestAnglesQ15(t *testing.T) {
	const n = 720
	start, step := float32(-math.Pi), float32(math.Pi/360)
	a := NewAnglesQ15(n, start, step)
	if len(a.Sin) != n || len(a.Cos) != n {
		t.Fatalf("lengths %d, %d, want %d", len(a.Sin), len(a.Cos), n)
	}
	for i := 0; i < n; i++ {
		s, c := math.Sincos(float64(start) + float64(i)*float64(step))
		if d := math.Abs(float64(a.Sin[i]) - math.Round(32768*s)); d > 1 {
			t.Fatalf("Sin[%d] = %d, want %v within 1", i, a.Sin[i], math.Round(32768*s))
		}
		if d := math.Abs(float64(a.Cos[i]) - math.Round(32768*c)); d > 1 {
			t.Fatalf("Cos[%d] = %d, want %v within 1", i, a.Cos[i], math.Round(32768*c))
		}
		if a.Sin[i] > 32767 || a.Sin[i] < -32767 || a.Cos[i] > 32767 || a.Cos[i] < -32767 {
			t.Fatalf("index %d outside [-32767, 32767]", i)
		}
	}
}

func TestFixedSizeMustBeAPowerOfTwo(t *testing.T) {
	panics := func(f func()) (p bool) {
		defer func() { p = recover() != nil }()
		f()
		return
	}
	for _, n := range []Size{-4, 0, 1, 2, 3, 6, 100, 1000, 4097} {
		for name, f := range map[string]func(){
			"NewTableQ15": func() { NewTableQ15(n) }, "NewLerpQ15": func() { NewLerpQ15(n) },
			"NewExpQ16": func() { NewExpQ16(n) }, "NewLogQ16": func() { NewLogQ16(n) },
		} {
			if !panics(f) {
				t.Errorf("%s(%d) did not panic", name, n)
			}
		}
	}
	for _, n := range []Size{4, 8, 64, 512, 1 << 16} {
		if !hasTable(n) {
			continue
		}
		if panics(func() { NewTableQ15(n); NewLerpQ15(n); NewExpQ16(n); NewLogQ16(n) }) {
			t.Errorf("size %d panicked", n)
		}
	}
	if !panics(func() { NewLogQ16(1 << 17) }) {
		t.Errorf("NewLogQ16(1<<17) did not panic: the mantissa step would not fit the Q15 fraction")
	}
}

var isink int32

// SPEC 5.1 and 5.2: no allocation per call; the constructors hold the allocation.
func TestFixedAllocs(t *testing.T) {
	tb, lp, an, ex, lg := NewTableQ15(256), NewLerpQ15(256), NewAnglesQ15(256, 0, 0.1), NewExpQ16(256), NewLogQ16(256)
	for name, f := range map[string]func(){
		"TableQ15": func() { s, c := tb.SinCos(98765); isink += s + c + tb.Sin(2) + tb.Cos(3) },
		"LerpQ15":  func() { s, c := lp.SinCos(98765); isink += s + c + lp.Sin(2) + lp.Cos(3) },
		"Angles":   func() { isink += an.Sin[7] + an.Cos[9] },
		"ExpQ16":   func() { isink += ex.Call(-123456) + ex.Call(1<<20) },
		"LogQ16":   func() { isink += lg.Call(123456) + lg.Call(0) },
	} {
		if a := testing.AllocsPerRun(100, f); a != 0 {
			t.Errorf("%s: %v allocations per call, want 0", name, a)
		}
	}
	for name, f := range map[string]func(){
		"NewTableQ15":  func() { _ = NewTableQ15(256) },
		"NewLerpQ15":   func() { _ = NewLerpQ15(256) },
		"NewAnglesQ15": func() { _ = NewAnglesQ15(256, 0, 0.1) },
		"NewExpQ16":    func() { _ = NewExpQ16(256) },
		"NewLogQ16":    func() { _ = NewLogQ16(256) },
	} {
		if a := testing.AllocsPerRun(20, f); a < minNewAllocs || a > 3 {
			t.Errorf("%s: %v allocations, want 1 to 3 (the object and its tables, nothing else)", name, a)
		}
	}
}

var as [1024]int32 // angles in Q16.16 covering [-12, 12) rad

func init() {
	for i := range as {
		as[i] = int32(-12*65536 + 24*65536*i/1024)
	}
}

func BenchmarkTableQ15Sin1024(b *testing.B) {
	t := NewTableQ15(Size1024)
	for i := 0; i < b.N; i++ {
		isink += t.Sin(as[i&1023])
	}
}

func BenchmarkLerpQ15Sin1024(b *testing.B) {
	t := NewLerpQ15(Size1024)
	for i := 0; i < b.N; i++ {
		isink += t.Sin(as[i&1023])
	}
}

func BenchmarkLerpQ15SinCos1024(b *testing.B) {
	t := NewLerpQ15(Size1024)
	for i := 0; i < b.N; i++ {
		s, c := t.SinCos(as[i&1023])
		isink += s + c
	}
}

func BenchmarkExpQ16_1024(b *testing.B) {
	e := NewExpQ16(Size1024)
	for i := 0; i < b.N; i++ {
		isink += e.Call(as[i&1023] * 8)
	}
}

func BenchmarkLogQ16_1024(b *testing.B) {
	l := NewLogQ16(Size1024)
	for i := 0; i < b.N; i++ {
		isink += l.Call(uint32(as[i&1023]) | 1)
	}
}
