package types

import (
	"strconv"
	"testing"
)

// The paths the clamp, cast and stride-offset helpers sit on: bulk clamping at a size where the loop dominates and at
// one where the call does, strided clamping and copying, and the single-value clamps.

func benchTable[T float32 | float64 | int | int64 | int32 | int16](n int) []T {
	out := make([]T, n)
	for i := range out {
		out[i] = T((i*7919)%70000 - 35000)
	}
	return out
}

func BenchmarkClampBulk(b *testing.B) {
	for _, n := range []int{16, 1024} {
		b.Run("float32_to_int8/"+strconv.Itoa(n), func(b *testing.B) {
			src, dst := benchTable[float32](n), make([]int8, n)
			b.ReportAllocs()
			for b.Loop() {
				CastClampedAny(dst, src)
			}
		})
		b.Run("float64_to_int16/"+strconv.Itoa(n), func(b *testing.B) {
			src, dst := benchTable[float64](n), make([]int16, n)
			b.ReportAllocs()
			for b.Loop() {
				CastClampedAny(dst, src)
			}
		})
		b.Run("int64_to_int32/"+strconv.Itoa(n), func(b *testing.B) {
			src, dst := benchTable[int64](n), make([]int32, n)
			b.ReportAllocs()
			for b.Loop() {
				CastClampedAny(dst, src)
			}
		})
		b.Run("float32_to_int64/"+strconv.Itoa(n), func(b *testing.B) {
			src, dst := benchTable[float32](n), make([]int64, n)
			b.ReportAllocs()
			for b.Loop() {
				CastClampedAny(dst, src)
			}
		})
		b.Run("float64_to_int/"+strconv.Itoa(n), func(b *testing.B) {
			src, dst := benchTable[float64](n), make([]int, n)
			b.ReportAllocs()
			for b.Loop() {
				CastClampedAny(dst, src)
			}
		})
	}
}

func BenchmarkClampStrided(b *testing.B) {
	shape := []int{32, 32}
	dstStrides, srcStrides := []int{1, 32}, []int{32, 1}
	b.Run("float32_to_int8_transposed", func(b *testing.B) {
		s, d := benchTable[float32](1024), make([]int8, 1024)
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, shape, dstStrides, srcStrides)
		}
	})
	b.Run("float64_to_int16_transposed", func(b *testing.B) {
		s, d := benchTable[float64](1024), make([]int16, 1024)
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, shape, dstStrides, srcStrides)
		}
	})
	b.Run("int64_to_int32_transposed", func(b *testing.B) {
		s, d := benchTable[int64](1024), make([]int32, 1024)
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, shape, dstStrides, srcStrides)
		}
	})
	b.Run("float32_to_int64_transposed", func(b *testing.B) {
		s, d := benchTable[float32](1024), make([]int64, 1024)
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, shape, dstStrides, srcStrides)
		}
	})
	b.Run("float64_to_int_transposed", func(b *testing.B) {
		s, d := benchTable[float64](1024), make([]int, 1024)
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, shape, dstStrides, srcStrides)
		}
	})
	b.Run("float64_same_type_transposed", func(b *testing.B) {
		s, d := benchTable[float64](1024), make([]float64, 1024)
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, shape, dstStrides, srcStrides)
		}
	})
	b.Run("float64_to_float32_transposed", func(b *testing.B) {
		s, d := benchTable[float64](1024), make([]float32, 1024)
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, shape, dstStrides, srcStrides)
		}
	})
	b.Run("float32_to_int8_three_dims", func(b *testing.B) {
		s, d := benchTable[float32](1024), make([]int8, 1024)
		sh := []int{8, 16, 8}
		b.ReportAllocs()
		for b.Loop() {
			CastClampedStridedAny(d, s, sh, []int{1, 8, 128}, []int{128, 8, 1})
		}
	})
}

var sinkI8 int8
var sinkI16 int16
var sinkI32 int32

func BenchmarkClampValue(b *testing.B) {
	f32, f64, i64 := benchTable[float32](1024), benchTable[float64](1024), benchTable[int64](1024)
	b.Run("ClampToInt8Value/float32", func(b *testing.B) {
		for b.Loop() {
			for _, v := range f32 {
				sinkI8 = ClampToInt8Value(v)
			}
		}
	})
	b.Run("ClampToInt16Value/float64", func(b *testing.B) {
		for b.Loop() {
			for _, v := range f64 {
				sinkI16 = ClampToInt16Value(v)
			}
		}
	})
	b.Run("CastClampedValue/float32_to_int8", func(b *testing.B) {
		for b.Loop() {
			for _, v := range f32 {
				sinkI8 = CastClampedValue[float32, int8](v)
			}
		}
	})
	b.Run("CastClampedValue/int64_to_int16", func(b *testing.B) {
		for b.Loop() {
			for _, v := range i64 {
				sinkI16 = CastClampedValue[int64, int16](v)
			}
		}
	})
	b.Run("CastClampedValue/float64_to_int32", func(b *testing.B) {
		for b.Loop() {
			for _, v := range f64 {
				sinkI32 = CastClampedValue[float64, int32](v)
			}
		}
	})
}
