package types

import (
	shp "github.com/itohio/EasyRobot/x/types/shape"
)

// uint8 (tensor dtype UINT8) and complex64 (C64) are not NumberReal, so the
// generic dispatch of CastClampedAny, CopyClampedAny and their strided forms
// cannot carry them. castExtra is the one place that does, reached only from
// the fall-through of those dispatches: the existing real-to-real paths run
// exactly as before.
//
// Rules, matching CastFromComplex and ValueConvert:
//   - anything -> uint8 clamps to [0, 255] (fractions truncate);
//   - uint8 -> int8 clamps to 127, uint8 to any wider type is exact;
//   - complex64 -> real keeps the real part, then clamps like float32 -> real;
//   - real -> complex64 has a zero imaginary part.

// layout says how many elements move and in which order. strided=false moves the
// first n elements of both slices (n < 0: as many as both hold); strided=true
// walks shape with the two stride sets.
type layout struct {
	n          int
	strided    bool
	shape      []int
	dstStrides []int
	srcStrides []int
}

// hasExtra reports whether data is a slice of one of the types castExtra adds.
func hasExtra(data any) bool {
	switch data.(type) {
	case []uint8, []complex64:
		return true
	}
	return false
}

// castExtra converts srcData into dstData when either is []uint8 or []complex64.
// It returns dstData, or nil when the pair is not one it supports.
func castExtra(dstData, srcData any, l layout) any {
	switch dst := dstData.(type) {
	case []uint8:
		if !castToUint8(dst, srcData, l) {
			return nil
		}
		return dstData
	case []complex64:
		if !castToComplex64(dst, srcData, l) {
			return nil
		}
		return dstData
	}
	switch src := srcData.(type) {
	case []uint8:
		if !castFromUint8(dstData, src, l) {
			return nil
		}
		return dstData
	case []complex64:
		if !castFromComplex64(dstData, src, l) {
			return nil
		}
		return dstData
	}
	return nil
}

// castExtraAll and castExtraStrided build the layout here rather than in the
// callers, so the hot dispatch functions keep a small frame.
func castExtraAll(dstData, srcData any) any {
	return castExtra(dstData, srcData, layout{n: -1})
}

func castExtraStrided(dstData, srcData any, shape, dstStrides, srcStrides []int) {
	castExtra(dstData, srcData, layout{strided: true, shape: shape, dstStrides: dstStrides, srcStrides: srcStrides})
}

// uint8Clampable are the sources that can exceed [0, 255]; int8 only goes below.
type uint8Clampable interface {
	~float64 | ~float32 | ~int64 | ~int | ~int32 | ~int16
}

func clampToUint8[U uint8Clampable](v U) uint8 {
	if v > U(255) {
		return 255
	}
	if v < 0 {
		return 0
	}
	return uint8(v)
}

func int8ToUint8(v int8) uint8 {
	if v < 0 {
		return 0
	}
	return uint8(v)
}

func complexToUint8(v complex64) uint8 { return clampToUint8(real(v)) }

func uint8ToInt8(v uint8) int8 {
	if v > 127 {
		return 127
	}
	return int8(v)
}

func uint8ToComplex(v uint8) complex64 { return complex(float32(v), 0) }

func castToUint8(dst []uint8, srcData any, l layout) bool {
	switch src := srcData.(type) {
	case []uint8:
		apply(dst, src, l, identity[uint8])
	case []complex64:
		apply(dst, src, l, complexToUint8)
	case []float64:
		apply(dst, src, l, clampToUint8[float64])
	case []float32:
		apply(dst, src, l, clampToUint8[float32])
	case []int64:
		apply(dst, src, l, clampToUint8[int64])
	case []int:
		apply(dst, src, l, clampToUint8[int])
	case []int32:
		apply(dst, src, l, clampToUint8[int32])
	case []int16:
		apply(dst, src, l, clampToUint8[int16])
	case []int8:
		apply(dst, src, l, int8ToUint8)
	default:
		return false
	}
	return true
}

func castToComplex64(dst []complex64, srcData any, l layout) bool {
	switch src := srcData.(type) {
	case []complex64:
		apply(dst, src, l, identity[complex64])
	case []uint8:
		apply(dst, src, l, uint8ToComplex)
	case []float64:
		apply(dst, src, l, realConvertComplex[float64])
	case []float32:
		apply(dst, src, l, realConvertComplex[float32])
	case []int64:
		apply(dst, src, l, realConvertComplex[int64])
	case []int:
		apply(dst, src, l, realConvertComplex[int])
	case []int32:
		apply(dst, src, l, realConvertComplex[int32])
	case []int16:
		apply(dst, src, l, realConvertComplex[int16])
	case []int8:
		apply(dst, src, l, realConvertComplex[int8])
	default:
		return false
	}
	return true
}

// castFromUint8 handles a uint8 source with a real destination.
func castFromUint8(dstData any, src []uint8, l layout) bool {
	switch dst := dstData.(type) {
	case []float64:
		apply(dst, src, l, uint8Widen[float64])
	case []float32:
		apply(dst, src, l, uint8Widen[float32])
	case []int64:
		apply(dst, src, l, uint8Widen[int64])
	case []int:
		apply(dst, src, l, uint8Widen[int])
	case []int32:
		apply(dst, src, l, uint8Widen[int32])
	case []int16:
		apply(dst, src, l, uint8Widen[int16])
	case []int8:
		apply(dst, src, l, uint8ToInt8)
	default:
		return false
	}
	return true
}

func uint8Widen[T NumberReal](v uint8) T { return T(v) }

// castFromComplex64 handles a complex64 source with a real destination.
func castFromComplex64(dstData any, src []complex64, l layout) bool {
	switch dst := dstData.(type) {
	case []float64:
		apply(dst, src, l, complexConvertReal[float64])
	case []float32:
		apply(dst, src, l, complexConvertReal[float32])
	case []int64:
		apply(dst, src, l, complexConvertReal[int64])
	case []int:
		apply(dst, src, l, complexConvertReal[int])
	case []int32:
		apply(dst, src, l, complexConvertReal[int32])
	case []int16:
		apply(dst, src, l, complexConvertReal[int16])
	case []int8:
		apply(dst, src, l, complexConvertReal[int8])
	default:
		return false
	}
	return true
}

func identity[T any](v T) T { return v }

// apply stores f(src[i]) into dst for the elements l selects. f is a top-level
// function, so nothing is allocated per call or per element.
func apply[T, U any](dst []T, src []U, l layout, f func(U) T) {
	if !l.strided {
		n := min(len(dst), len(src))
		if l.n >= 0 && l.n < n {
			n = l.n
		}
		for i := 0; i < n; i++ {
			dst[i] = f(src[i])
		}
		return
	}

	nd := len(l.shape)
	var idx [shp.MAX_DIMS]int
	if nd == 0 || nd > len(idx) {
		return
	}
	for _, d := range l.shape {
		if d <= 0 {
			return
		}
	}
	var dsBuf, ssBuf [shp.MAX_DIMS]int
	dstStrides := shp.EnsureStrides(dsBuf[:], l.dstStrides, l.shape)
	srcStrides := shp.EnsureStrides(ssBuf[:], l.srcStrides, l.shape)
	for {
		dOff, sOff := 0, 0
		for d := 0; d < nd; d++ {
			dOff += idx[d] * dstStrides[d]
			sOff += idx[d] * srcStrides[d]
		}
		dst[dOff] = f(src[sOff])

		d := nd - 1
		for ; d >= 0; d-- {
			idx[d]++
			if idx[d] < l.shape[d] {
				break
			}
			idx[d] = 0
		}
		if d < 0 {
			return
		}
	}
}
