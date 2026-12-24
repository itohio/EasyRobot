package types

import (
	"reflect"
	"testing"
)

// uint8 and complex64 are tensor dtypes (UINT8, C64) that the real-number
// dispatch of CastClampedAny / CopyClamped*Any did not carry: they returned nil
// or silently did nothing.

func TestCastClampedAny_Uint8(t *testing.T) {
	// uint8 -> wider types is exact.
	u := []uint8{0, 1, 127, 128, 255}
	f := make([]float32, len(u))
	if CastClampedAny(f, u) == nil {
		t.Fatal("uint8 -> float32 returned nil")
	}
	if want := []float32{0, 1, 127, 128, 255}; !reflect.DeepEqual(f, want) {
		t.Errorf("uint8 -> float32 = %v, want %v", f, want)
	}
	i16 := make([]int16, len(u))
	CastClampedAny(i16, u)
	if want := []int16{0, 1, 127, 128, 255}; !reflect.DeepEqual(i16, want) {
		t.Errorf("uint8 -> int16 = %v, want %v", i16, want)
	}

	// uint8 -> int8 clamps at 127, like every other down-conversion.
	i8 := make([]int8, len(u))
	CastClampedAny(i8, u)
	if want := []int8{0, 1, 127, 127, 127}; !reflect.DeepEqual(i8, want) {
		t.Errorf("uint8 -> int8 = %v, want %v", i8, want)
	}

	// Anything -> uint8 clamps at 0 and 255.
	fs := []float32{-5, 0, 3.9, 255, 300}
	got := make([]uint8, len(fs))
	if CastClampedAny(got, fs) == nil {
		t.Fatal("float32 -> uint8 returned nil")
	}
	if want := []uint8{0, 0, 3, 255, 255}; !reflect.DeepEqual(got, want) {
		t.Errorf("float32 -> uint8 = %v, want %v", got, want)
	}
	gi := make([]uint8, 4)
	CastClampedAny(gi, []int32{-1, 7, 256, 1 << 20})
	if want := []uint8{0, 7, 255, 255}; !reflect.DeepEqual(gi, want) {
		t.Errorf("int32 -> uint8 = %v, want %v", gi, want)
	}
	g8 := make([]uint8, 3)
	CastClampedAny(g8, []int8{-128, -1, 127})
	if want := []uint8{0, 0, 127}; !reflect.DeepEqual(g8, want) {
		t.Errorf("int8 -> uint8 = %v, want %v", g8, want)
	}

	// Same type is a copy; uint8 -> float32 -> uint8 round-trips.
	same := make([]uint8, len(u))
	CastClampedAny(same, u)
	if !reflect.DeepEqual(same, u) {
		t.Errorf("uint8 -> uint8 = %v, want %v", same, u)
	}
	back := make([]uint8, len(u))
	CastClampedAny(back, f)
	if !reflect.DeepEqual(back, u) {
		t.Errorf("round trip = %v, want %v", back, u)
	}
}

func TestCastClampedAny_Complex64IsItsRealPart(t *testing.T) {
	// The package's rule (CastFromComplex, ValueConvert): complex -> real keeps the
	// real part, real -> complex has a zero imaginary part.
	c := []complex64{complex(1, 2), complex(-3, 9), complex(300, 0)}

	f := make([]float32, len(c))
	if CastClampedAny(f, c) == nil {
		t.Fatal("complex64 -> float32 returned nil")
	}
	if want := []float32{1, -3, 300}; !reflect.DeepEqual(f, want) {
		t.Errorf("complex64 -> float32 = %v, want %v", f, want)
	}
	i8 := make([]int8, len(c))
	CastClampedAny(i8, c)
	if want := []int8{1, -3, 127}; !reflect.DeepEqual(i8, want) {
		t.Errorf("complex64 -> int8 = %v, want %v", i8, want)
	}
	u8 := make([]uint8, len(c))
	CastClampedAny(u8, c)
	if want := []uint8{1, 0, 255}; !reflect.DeepEqual(u8, want) {
		t.Errorf("complex64 -> uint8 = %v, want %v", u8, want)
	}

	cc := make([]complex64, 3)
	if CastClampedAny(cc, []float32{1, -2, 3}) == nil {
		t.Fatal("float32 -> complex64 returned nil")
	}
	if want := []complex64{1, -2, 3}; !reflect.DeepEqual(cc, want) {
		t.Errorf("float32 -> complex64 = %v, want %v", cc, want)
	}
	CastClampedAny(cc, []uint8{9, 8, 7})
	if want := []complex64{9, 8, 7}; !reflect.DeepEqual(cc, want) {
		t.Errorf("uint8 -> complex64 = %v, want %v", cc, want)
	}
	CastClampedAny(cc, c)
	if !reflect.DeepEqual(cc, c) {
		t.Errorf("complex64 -> complex64 = %v, want %v", cc, c)
	}
}

func TestCopyClampedAny_Uint8AndComplex64(t *testing.T) {
	// Only the first n elements move.
	dst := make([]uint8, 4)
	CopyClampedAny(dst, []float32{1, 2, 300, 4}, 3)
	if want := []uint8{1, 2, 255, 0}; !reflect.DeepEqual(dst, want) {
		t.Errorf("CopyClampedAny float32 -> uint8 n=3 = %v, want %v", dst, want)
	}
	f := make([]float32, 3)
	CopyClampedAny(f, []uint8{5, 6, 7}, 3)
	if want := []float32{5, 6, 7}; !reflect.DeepEqual(f, want) {
		t.Errorf("CopyClampedAny uint8 -> float32 = %v, want %v", f, want)
	}
	c := make([]complex64, 2)
	CopyClampedAny(c, []int16{4, -5}, 2)
	if want := []complex64{4, -5}; !reflect.DeepEqual(c, want) {
		t.Errorf("CopyClampedAny int16 -> complex64 = %v, want %v", c, want)
	}
	r := make([]int32, 2)
	CopyClampedAny(r, []complex64{complex(8, 1), complex(-9, 1)}, 2)
	if want := []int32{8, -9}; !reflect.DeepEqual(r, want) {
		t.Errorf("CopyClampedAny complex64 -> int32 = %v, want %v", r, want)
	}
}

func TestStridedAny_Uint8AndComplex64(t *testing.T) {
	// dst strides {1,2}, src strides {3,1} over shape 2x3: the first pass is the transpose [1 4 2 5 3 6]; applying it to its own output walks the same offsets again.
	shape := []int{2, 3}
	dstStr, srcStr := []int{1, 2}, []int{3, 1}
	src := []float32{1, 2, 3, 4, 5, 6}
	want := []uint8{1, 4, 2, 5, 3, 6}

	for name, fn := range map[string]func(dst, src any){
		"CastClampedStridedAny": func(d, s any) { CastClampedStridedAny(d, s, shape, dstStr, srcStr) },
		"CopyClampedStridedAny": func(d, s any) { CopyClampedStridedAny(d, s, shape, dstStr, srcStr) },
	} {
		u := make([]uint8, 6)
		fn(u, src)
		if !reflect.DeepEqual(u, want) {
			t.Errorf("%s float32 -> uint8 = %v, want %v", name, u, want)
		}
		f := make([]float32, 6)
		fn(f, u)
		if wf := []float32{1, 5, 4, 3, 2, 6}; !reflect.DeepEqual(f, wf) {
			t.Errorf("%s uint8 -> float32 = %v, want %v", name, f, wf)
		}
		c := make([]complex64, 6)
		fn(c, src)
		if wc := []complex64{1, 4, 2, 5, 3, 6}; !reflect.DeepEqual(c, wc) {
			t.Errorf("%s float32 -> complex64 = %v, want %v", name, c, wc)
		}
		back := make([]int16, 6)
		fn(back, c)
		if wb := []int16{1, 5, 4, 3, 2, 6}; !reflect.DeepEqual(back, wb) {
			t.Errorf("%s complex64 -> int16 = %v, want %v", name, back, wb)
		}
		same := make([]uint8, 6)
		fn(same, u)
		if ws := []uint8{1, 5, 4, 3, 2, 6}; !reflect.DeepEqual(same, ws) {
			t.Errorf("%s uint8 -> uint8 = %v, want %v", name, same, ws)
		}
	}
}

func TestCastClampedAny_UnsupportedTypeIsNil(t *testing.T) {
	if got := CastClampedAny(make([]uint16, 2), []float32{1, 2}); got != nil {
		t.Errorf("uint16 destination = %v, want nil (unsupported)", got)
	}
	if got := CastClampedAny(make([]float32, 2), []string{"a", "b"}); got != nil {
		t.Errorf("string source = %v, want nil (unsupported)", got)
	}
}

func TestCastClampedAny_Uint8NoAllocation(t *testing.T) {
	var dst any = make([]float32, 64)
	var src any = make([]uint8, 64)
	var dstU any = make([]uint8, 64)
	var srcF any = make([]float32, 64)
	if n := testing.AllocsPerRun(50, func() { CastClampedAny(dst, src) }); n != 0 {
		t.Errorf("uint8 -> float32 allocs = %v, want 0", n)
	}
	if n := testing.AllocsPerRun(50, func() { CastClampedAny(dstU, srcF) }); n != 0 {
		t.Errorf("float32 -> uint8 allocs = %v, want 0", n)
	}
}
