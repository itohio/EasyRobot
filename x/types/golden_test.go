package types

import (
	"bufio"
	"crypto/sha256"
	"encoding/binary"
	"flag"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"runtime"
	"sort"
	"strings"
	"testing"

	shp "github.com/itohio/EasyRobot/x/types/shape"
)

var updateGolden = flag.Bool("update-golden", false, "rewrite this architecture's lines of testdata/golden.txt from this run")

// dtype is one element type of the conversions: a boundary table of that type and a way to write results as bytes.
type dtype struct {
	name  string
	table func() any
	zeros func(n int) any
	bytes func(v any) []byte
}

func f64bits(x float64) []byte {
	return binary.LittleEndian.AppendUint64(nil, math.Float64bits(x))
}

// boundaryFloats are the values a float is converted at: the edges of every integer width and their neighbours (the
// float32 neighbours collapse onto the edge, which is the point), zeros of both signs, and the non-finite.
var boundaryFloats = []float64{
	0, math.Copysign(0, -1), 1, -1, 0.5, -0.5, 1.5, -1.5, 126.5, 127, 127.5, 128, -128, -128.5, -129,
	254.5, 255, 255.5, 256, 32766.5, 32767, 32767.5, 32768, -32768, -32768.5, -32769, 65535, 65536,
	2147483646, 2147483647, 2147483648, 2147483649, -2147483648, -2147483649, 4294967296,
	9.2e18, 9223372036854775807, 9.3e18, -9.2e18, -9223372036854775808, -9.3e18, 1e19, 1e30, -1e30,
	3.4e38, -3.4e38, math.MaxFloat32, math.SmallestNonzeroFloat32, 1e-45, 1e300, -1e300,
	math.MaxFloat64, math.NaN(), math.Inf(1), math.Inf(-1),
}

// boundaryInts are the integers every width is converted at, filtered to those the width holds.
var boundaryInts = []int64{
	0, 1, -1, 2, -2, 100, -100, 126, 127, 128, 129, -127, -128, -129, 254, 255, 256, 257, -255, -256,
	32766, 32767, 32768, 32769, -32767, -32768, -32769, 65535, 65536, -65535, -65536,
	2147483646, 2147483647, 2147483648, 2147483649, -2147483647, -2147483648, -2147483649, 4294967295, 4294967296,
	9223372036854775806, 9223372036854775807, -9223372036854775807, -9223372036854775808,
}

func intTable[T int | int8 | int16 | int32 | int64](lo, hi T) []T {
	var out []T
	for _, v := range boundaryInts {
		if v >= int64(lo) && v <= int64(hi) {
			out = append(out, T(v))
		}
	}
	return append(out, lo, hi, lo+1, hi-1)
}

func floatTable[T float32 | float64]() []T {
	out := make([]T, len(boundaryFloats))
	for i, v := range boundaryFloats {
		out[i] = T(v)
	}
	return out
}

func i64bytes(v int64) []byte { return binary.LittleEndian.AppendUint64(nil, uint64(v)) }

var dtypes = []dtype{
	{"float32", func() any { return floatTable[float32]() }, func(n int) any { return make([]float32, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]float32) {
				b = binary.LittleEndian.AppendUint32(b, math.Float32bits(x))
			}
			return b
		}},
	{"float64", func() any { return floatTable[float64]() }, func(n int) any { return make([]float64, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]float64) {
				b = append(b, f64bits(x)...)
			}
			return b
		}},
	{"int", func() any { return intTable(math.MinInt, math.MaxInt) }, func(n int) any { return make([]int, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]int) {
				b = append(b, i64bytes(int64(x))...)
			}
			return b
		}},
	{"int64", func() any { return intTable[int64](math.MinInt64, math.MaxInt64) }, func(n int) any { return make([]int64, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]int64) {
				b = append(b, i64bytes(x)...)
			}
			return b
		}},
	{"int32", func() any { return intTable[int32](math.MinInt32, math.MaxInt32) }, func(n int) any { return make([]int32, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]int32) {
				b = append(b, i64bytes(int64(x))...)
			}
			return b
		}},
	{"int16", func() any { return intTable[int16](math.MinInt16, math.MaxInt16) }, func(n int) any { return make([]int16, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]int16) {
				b = append(b, i64bytes(int64(x))...)
			}
			return b
		}},
	{"int8", func() any { return intTable[int8](math.MinInt8, math.MaxInt8) }, func(n int) any { return make([]int8, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]int8) {
				b = append(b, i64bytes(int64(x))...)
			}
			return b
		}},
	{"uint8", func() any { return []uint8{0, 1, 2, 100, 126, 127, 128, 129, 200, 254, 255} }, func(n int) any { return make([]uint8, n) },
		func(v any) []byte { return append([]byte(nil), v.([]uint8)...) }},
	{"complex64", func() any {
		out := make([]complex64, 0, len(boundaryFloats))
		for i, v := range boundaryFloats {
			out = append(out, complex(float32(v), float32(i)-3))
		}
		return out
	}, func(n int) any { return make([]complex64, n) },
		func(v any) []byte {
			var b []byte
			for _, x := range v.([]complex64) {
				b = binary.LittleEndian.AppendUint32(b, math.Float32bits(real(x)))
				b = binary.LittleEndian.AppendUint32(b, math.Float32bits(imag(x)))
			}
			return b
		}},
}

// repeat returns a slice of the same type as v, n long, whose elements cycle through v's.
func repeat(v any, n int) any {
	switch s := v.(type) {
	case []float32:
		return cycle(s, n)
	case []float64:
		return cycle(s, n)
	case []int:
		return cycle(s, n)
	case []int64:
		return cycle(s, n)
	case []int32:
		return cycle(s, n)
	case []int16:
		return cycle(s, n)
	case []int8:
		return cycle(s, n)
	case []uint8:
		return cycle(s, n)
	case []complex64:
		return cycle(s, n)
	}
	panic("repeat: unknown type")
}

func cycle[T any](s []T, n int) []T {
	out := make([]T, n)
	for i := range out {
		out[i] = s[i%len(s)]
	}
	return out
}

func lenOf(v any) int {
	switch s := v.(type) {
	case []float32:
		return len(s)
	case []float64:
		return len(s)
	case []int:
		return len(s)
	case []int64:
		return len(s)
	case []int32:
		return len(s)
	case []int16:
		return len(s)
	case []int8:
		return len(s)
	case []uint8:
		return len(s)
	case []complex64:
		return len(s)
	}
	panic("lenOf: unknown type")
}

// result is a case's output as a hash: the destination's bytes, and whether the call said it did not take the pair.
func result(d dtype, dst any, taken bool) string {
	h := sha256.New()
	if taken {
		h.Write([]byte{1})
	}
	h.Write(d.bytes(dst))
	return fmt.Sprintf("%x", h.Sum(nil))[:12]
}

type layoutCase struct {
	name       string
	shape      []int
	srcStrides []int
	dstStrides []int
	srcN, dstN int
}

var stridedLayouts = []layoutCase{
	{"contiguous, strides left out", []int{24}, nil, nil, 24, 24},
	{"transposed destination", []int{4, 6}, []int{6, 1}, []int{1, 4}, 24, 24},
	{"permuted axes of three", []int{2, 3, 4}, []int{12, 4, 1}, []int{1, 2, 6}, 24, 24},
	{"sparse source", []int{3, 4}, []int{8, 2}, []int{4, 1}, 24, 24},
	{"a zero dimension", []int{3, 0, 2}, []int{2, 2, 1}, []int{2, 2, 1}, 24, 24},
	{"destination shorter than the source", []int{5}, nil, nil, 24, 8},
	{"strided both", []int{2, 3}, []int{6, 2}, []int{9, 3}, 24, 24},
}

// goldenCases runs every conversion entry point over every pair of types, and returns case name -> hash.
func goldenCases() map[string]string {
	out := map[string]string{}
	for _, s := range dtypes {
		for _, d := range dtypes {
			pair := d.name + " from " + s.name
			// CastClampedAny: the whole boundary table
			{
				src := s.table()
				dst := d.zeros(lenOf(src))
				r := CastClampedAny(dst, src)
				out["CastClampedAny "+pair] = result(d, dst, r != nil)
			}
			// CastClampedAny: a destination shorter than the source
			{
				src := s.table()
				dst := d.zeros(lenOf(src) / 2)
				r := CastClampedAny(dst, src)
				out["CastClampedAny short destination "+pair] = result(d, dst, r != nil)
			}
			// CopyClampedAny: all, and the first 5
			for _, n := range []int{-1, 5} {
				src := s.table()
				m := lenOf(src)
				dst := d.zeros(m)
				k := n
				if n < 0 {
					k = m
				}
				CopyClampedAny(dst, src, k)
				out[fmt.Sprintf("CopyClampedAny n=%d %s", n, pair)] = result(d, dst, true)
			}
			for _, l := range stridedLayouts {
				src := repeat(s.table(), l.srcN)
				dst := d.zeros(l.dstN)
				CastClampedStridedAny(dst, src, l.shape, l.dstStrides, l.srcStrides)
				out["CastClampedStridedAny "+l.name+" "+pair] = result(d, dst, true)
				dst = d.zeros(l.dstN)
				CopyClampedStridedAny(dst, src, l.shape, l.dstStrides, l.srcStrides)
				out["CopyClampedStridedAny "+l.name+" "+pair] = result(d, dst, true)
			}
		}
	}
	for k, v := range valueCases() {
		out[k] = v
	}
	return out
}

const goldenPath = "testdata/golden.txt"

func readGolden(t *testing.T) map[string]string {
	t.Helper()
	f, err := os.Open(goldenPath)
	if err != nil {
		if *updateGolden && os.IsNotExist(err) {
			return map[string]string{}
		}
		t.Fatal(err)
	}
	defer f.Close()
	out := map[string]string{}
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		line := sc.Text()
		i := strings.LastIndexByte(line, ' ')
		if i < 0 {
			continue
		}
		out[line[:i]] = line[i+1:]
	}
	return out
}

// Every conversion entry point's result, over every pair of element types and a table of the values a conversion
// breaks at (the edges of each width and their neighbours, both zeros, NaN and the infinities), is the same bit for
// bit as when testdata/golden.txt was written, on this architecture (a float's conversion to an integer out of its
// range, and NaN's, differ between amd64 and arm64).
func TestConversionsArePinnedBitForBit(t *testing.T) {
	got := goldenCases()
	golden := readGolden(t)
	arch := runtime.GOARCH
	if *updateGolden {
		for k := range golden {
			if strings.HasPrefix(k, arch+" ") {
				delete(golden, k)
			}
		}
		for k, v := range got {
			golden[arch+" "+k] = v
		}
		keys := make([]string, 0, len(golden))
		for k := range golden {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		var b strings.Builder
		for _, k := range keys {
			fmt.Fprintf(&b, "%s %s\n", k, golden[k])
		}
		if err := os.WriteFile(goldenPath, []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	seen := 0
	for k := range golden {
		if strings.HasPrefix(k, arch+" ") {
			seen++
		}
	}
	if seen == 0 {
		t.Skipf("no golden lines for %s in %s: run with -update-golden on it", arch, goldenPath)
	}
	var bad []string
	for k, v := range got {
		want, ok := golden[arch+" "+k]
		if !ok {
			bad = append(bad, k+": not in the golden file")
		} else if want != v {
			bad = append(bad, k+": differs from the golden")
		}
	}
	if seen != len(got) {
		bad = append(bad, fmt.Sprintf("%d golden lines for %s, %d cases now", seen, arch, len(got)))
	}
	sort.Strings(bad)
	if len(bad) > 0 {
		if len(bad) > 20 {
			bad = append(bad[:20], fmt.Sprintf("... and %d more", len(bad)-20))
		}
		t.Fatalf("%d cases changed:\n%s", len(bad), strings.Join(bad, "\n"))
	}
}

// The stride offset of an index is the sum of index times stride over the dimensions, for random shapes, indices and
// strides (the negative ones too); it is exact, so it is compared with the definition.
func TestComputeStrideOffsetIsTheDotProduct(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for range 2000 {
		n := rng.IntN(7)
		indices, strides := make([]int, n), make([]int, n)
		want := 0
		for i := range n {
			indices[i], strides[i] = rng.IntN(50), rng.IntN(2001)-1000
			want += indices[i] * strides[i]
		}
		if got := shp.ComputeStrideOffset(indices, strides); got != want {
			t.Fatalf("ComputeStrideOffset(%v, %v) = %d, want %d", indices, strides, got, want)
		}
	}
}
