package fast

import (
	"math"
	"testing"
)

// One benchmark per type and operation at every named size, and the standard-library calls they replace, over the same
// inputs, for the README's table. Run: go test -run '^$' -bench 'Ops' -benchmem -count=5 ./x/math/fast
//
// Every loop reads one of 1024 inputs by index mask, so a call costs its own work plus an indexed load and an add;
// BenchmarkOps/Base is that loop with no call, the figure to subtract. Concrete types only (SPEC decision 5).

var (
	benchRad  [1024]float32 // radians in [-12, 12), as the accuracy tests' xs
	benchExp  [1024]float32 // [-12, 12): e^x spans 6e-6 to 1.6e5
	benchLog  [1024]float32 // positive floats in [1e-3, 1e3), log-spaced
	benchQAng [1024]int32   // AngleQ16 in [-12, 12) rad
	benchQExp [1024]int32   // Q16.16 in [-8, 8): inside ExpQ16's range, no saturation
	benchQLog [1024]uint32  // Q16.16 positive values in [1e-3, 1e3)
	benchF    float32
	benchI    int32
)

func init() {
	for i := range benchRad {
		f := float64(i) / 1024
		benchRad[i] = float32(-12 + 24*f)
		benchExp[i] = float32(-12 + 24*f)
		benchLog[i] = float32(math.Exp(math.Log(1e-3) + math.Log(1e6)*f))
		benchQAng[i] = int32(math.Round((-12 + 24*f) * 65536))
		benchQExp[i] = int32(math.Round((-8 + 16*f) * 65536))
		benchQLog[i] = uint32(math.Round(float64(benchLog[i]) * 65536))
	}
}

var benchSizes = []Size{Size64, Size256, Size1024, Size4096}

func sizeName(n Size) string {
	switch n {
	case Size64:
		return "64"
	case Size256:
		return "256"
	case Size1024:
		return "1024"
	}
	return "4096"
}

// each runs f once per named size as a sub-benchmark.
func each(b *testing.B, f func(b *testing.B, n Size)) {
	for _, n := range benchSizes {
		b.Run(sizeName(n), func(b *testing.B) { f(b, n) })
	}
}

func BenchmarkOps(b *testing.B) {
	b.Run("Base", func(b *testing.B) {
		var s float32
		for i := 0; i < b.N; i++ {
			s += benchRad[i&1023]
		}
		benchF = s
	})
	b.Run("MathSin", func(b *testing.B) {
		var s float32
		for i := 0; i < b.N; i++ {
			s += float32(math.Sin(float64(benchRad[i&1023])))
		}
		benchF = s
	})
	b.Run("MathCos", func(b *testing.B) {
		var s float32
		for i := 0; i < b.N; i++ {
			s += float32(math.Cos(float64(benchRad[i&1023])))
		}
		benchF = s
	})
	b.Run("MathSincos", func(b *testing.B) {
		var s float32
		for i := 0; i < b.N; i++ {
			a, c := math.Sincos(float64(benchRad[i&1023]))
			s += float32(a + c)
		}
		benchF = s
	})
	b.Run("MathExp", func(b *testing.B) {
		var s float32
		for i := 0; i < b.N; i++ {
			s += float32(math.Exp(float64(benchExp[i&1023])))
		}
		benchF = s
	})
	b.Run("MathLog", func(b *testing.B) {
		var s float32
		for i := 0; i < b.N; i++ {
			s += float32(math.Log(float64(benchLog[i&1023])))
		}
		benchF = s
	})

	b.Run("TableSin", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			t, s := NewTable(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += t.Sin(benchRad[i&1023])
			}
			benchF = s
		})
	})
	b.Run("TableCos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			t, s := NewTable(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += t.Cos(benchRad[i&1023])
			}
			benchF = s
		})
	})
	b.Run("TableSinCos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			t, s := NewTable(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				a, c := t.SinCos(benchRad[i&1023])
				s += a + c
			}
			benchF = s
		})
	})
	b.Run("LerpSin", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLerp(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += l.Sin(benchRad[i&1023])
			}
			benchF = s
		})
	})
	b.Run("LerpCos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLerp(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += l.Cos(benchRad[i&1023])
			}
			benchF = s
		})
	})
	b.Run("LerpSinCos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLerp(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				a, c := l.SinCos(benchRad[i&1023])
				s += a + c
			}
			benchF = s
		})
	})
	b.Run("Angles", func(b *testing.B) { // a read of the precomputed sin and cos of one angle; no size
		a, s := NewAngles(1024, 0, 0.01), float32(0)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			s += a.Sin[i&1023] + a.Cos[i&1023]
		}
		benchF = s
	})
	b.Run("Exp", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			e, s := NewExp(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += e.Call(benchExp[i&1023])
			}
			benchF = s
		})
	})
	b.Run("Log", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLog(n), float32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += l.Call(benchLog[i&1023])
			}
			benchF = s
		})
	})

	b.Run("TableQ15Sin", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			t, s := NewTableQ15(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += t.Sin(benchQAng[i&1023])
			}
			benchI = s
		})
	})
	b.Run("TableQ15Cos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			t, s := NewTableQ15(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += t.Cos(benchQAng[i&1023])
			}
			benchI = s
		})
	})
	b.Run("TableQ15SinCos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			t, s := NewTableQ15(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				a, c := t.SinCos(benchQAng[i&1023])
				s += a + c
			}
			benchI = s
		})
	})
	b.Run("LerpQ15Sin", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLerpQ15(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += l.Sin(benchQAng[i&1023])
			}
			benchI = s
		})
	})
	b.Run("LerpQ15Cos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLerpQ15(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += l.Cos(benchQAng[i&1023])
			}
			benchI = s
		})
	})
	b.Run("LerpQ15SinCos", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLerpQ15(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				a, c := l.SinCos(benchQAng[i&1023])
				s += a + c
			}
			benchI = s
		})
	})
	b.Run("AnglesQ15", func(b *testing.B) {
		a, s := NewAnglesQ15(1024, 0, 0.01), int32(0)
		b.ReportAllocs()
		b.ResetTimer()
		for i := 0; i < b.N; i++ {
			s += a.Sin[i&1023] + a.Cos[i&1023]
		}
		benchI = s
	})
	b.Run("ExpQ16", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			e, s := NewExpQ16(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += e.Call(benchQExp[i&1023])
			}
			benchI = s
		})
	})
	b.Run("LogQ16", func(b *testing.B) {
		each(b, func(b *testing.B, n Size) {
			l, s := NewLogQ16(n), int32(0)
			b.ReportAllocs()
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				s += l.Call(benchQLog[i&1023])
			}
			benchI = s
		})
	})
}
