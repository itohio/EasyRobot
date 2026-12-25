package types

import (
	"fmt"
	"math"
	"math/big"
	"strconv"
	"testing"
)

// The reference converts through exact arithmetic (math/big), by the rule the Go language and CastClampedAny's doc give: a real value
// goes to an integer type by truncation toward zero and then saturates to the type's range (to [0,255] for uint8), to a float type by
// rounding to nearest, and a complex value keeps its real part; to complex the value is the real part. NaN has no exact value: it is left out
// (the doc does not say where it goes).

type cell struct {
	exact *big.Float // the exact source value, nil for NaN
	inf   int        // +1 / -1 for the infinities, 0 otherwise
}

func exact(v float64) cell {
	if math.IsInf(v, 0) {
		if v > 0 {
			return cell{inf: 1}
		}
		return cell{inf: -1}
	}
	return cell{exact: new(big.Float).SetPrec(200).SetFloat64(v)}
}

func exactInt(v int64) cell { return cell{exact: new(big.Float).SetPrec(200).SetInt64(v)} }

type source struct {
	name  string
	data  any
	cells []cell
}

func sources() []source {
	f64 := []float64{0, 0.5, -0.5, 1.5, -1.5, 1.9999, -1.9999, 126.9, 127, 127.5, 128, -128, -128.5, -129, 254.9, 255, 255.5, 256, -1, 32767.5, 32768, -32768.5, -32769, 65535.5, 2147483647.5, 2147483648, -2147483648.5, -2147483649, 4e9, -4e9, 9.3e18, -9.3e18, 1e300, -1e300, math.MaxFloat64, math.Inf(1), math.Inf(-1)}
	var f32 []float32
	var f32c []cell
	for _, v := range []float32{0, 0.5, -0.5, 1.5, -1.5, 127.5, 128, -129, 255.5, 256, 32767.5, 32768, -32769, 16777216, 2147483648, 4e9, -4e9, 3e38, math.MaxFloat32, float32(math.Inf(1)), float32(math.Inf(-1))} {
		f32 = append(f32, v)
		f32c = append(f32c, exact(float64(v)))
	}
	var f64c []cell
	for _, v := range f64 {
		f64c = append(f64c, exact(v))
	}
	i64 := []int64{0, 1, -1, 127, 128, -128, -129, 255, 256, 32767, 32768, -32768, -32769, math.MaxInt32, math.MaxInt32 + 1, math.MinInt32, math.MinInt32 - 1, 1<<24 + 1, 1<<53 + 1, math.MaxInt64, math.MinInt64, math.MaxInt64 - 1}
	var i64c, intc, i32c, i16c, i8c, u8c []cell
	var ints []int
	var i32 []int32
	var i16 []int16
	var i8 []int8
	var u8 []uint8
	var c64 []complex64
	var c64c []cell
	for _, v := range i64 {
		i64c = append(i64c, exactInt(v))
	}
	for _, v := range i64 {
		if int64(int(v)) == v {
			ints = append(ints, int(v))
			intc = append(intc, exactInt(v))
		}
		if v >= math.MinInt32 && v <= math.MaxInt32 {
			i32 = append(i32, int32(v))
			i32c = append(i32c, exactInt(v))
		}
		if v >= math.MinInt16 && v <= math.MaxInt16 {
			i16 = append(i16, int16(v))
			i16c = append(i16c, exactInt(v))
		}
		if v >= math.MinInt8 && v <= math.MaxInt8 {
			i8 = append(i8, int8(v))
			i8c = append(i8c, exactInt(v))
		}
		if v >= 0 && v <= 255 {
			u8 = append(u8, uint8(v))
			u8c = append(u8c, exactInt(v))
		}
	}
	for _, v := range []float32{0, 1.5, -1.5, 300, -300, 255.5} {
		c64 = append(c64, complex(v, 7)) // the imaginary part is dropped
		c64c = append(c64c, exact(float64(v)))
	}
	return []source{
		{"float32", f32, f32c}, {"float64", f64, f64c}, {"int64", i64, i64c}, {"int", ints, intc}, {"int32", i32, i32c},
		{"int16", i16, i16c}, {"int8", i8, i8c}, {"uint8", u8, u8c}, {"complex64", c64, c64c},
	}
}

func clampBig(c cell, lo, hi *big.Int) *big.Int {
	if c.inf > 0 {
		return hi
	}
	if c.inf < 0 {
		return lo
	}
	n, _ := c.exact.Int(nil) // truncates toward zero
	if n.Cmp(lo) < 0 {
		return lo
	}
	if n.Cmp(hi) > 0 {
		return hi
	}
	return n
}

func intRange(bits int, signed bool) (*big.Int, *big.Int) {
	if !signed {
		return big.NewInt(0), new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), uint(bits)), big.NewInt(1))
	}
	hi := new(big.Int).Sub(new(big.Int).Lsh(big.NewInt(1), uint(bits-1)), big.NewInt(1))
	return new(big.Int).Neg(new(big.Int).Add(hi, big.NewInt(1))), hi
}

// want returns the reference result for converting one cell to dt as a string, comparable with show.
func want(c cell, dt DataType) string {
	switch dt {
	case INT8, INT48:
		lo, hi := intRange(8, true)
		return clampBig(c, lo, hi).String()
	case INT16:
		lo, hi := intRange(16, true)
		return clampBig(c, lo, hi).String()
	case INT32:
		lo, hi := intRange(32, true)
		return clampBig(c, lo, hi).String()
	case INT64:
		lo, hi := intRange(64, true)
		return clampBig(c, lo, hi).String()
	case INT:
		lo, hi := intRange(strconv.IntSize, true)
		return clampBig(c, lo, hi).String()
	case UINT8:
		lo, hi := intRange(8, false)
		return clampBig(c, lo, hi).String()
	case FP32, C64:
		if c.inf != 0 {
			return fmt.Sprint(float32(math.Inf(c.inf)))
		}
		f, _ := c.exact.Float32() // nearest
		return fmt.Sprint(f)
	case FP64:
		if c.inf != 0 {
			return fmt.Sprint(math.Inf(c.inf))
		}
		f, _ := c.exact.Float64()
		return fmt.Sprint(f)
	}
	return "?"
}

func show(data any, i int) string {
	switch d := data.(type) {
	case []float32:
		return fmt.Sprint(d[i])
	case []float64:
		return fmt.Sprint(d[i])
	case []complex64:
		if imag(d[i]) != 0 {
			return fmt.Sprintf("imag %v", imag(d[i]))
		}
		return fmt.Sprint(real(d[i]))
	case []int:
		return fmt.Sprint(d[i])
	case []int64:
		return fmt.Sprint(d[i])
	case []int32:
		return fmt.Sprint(d[i])
	case []int16:
		return fmt.Sprint(d[i])
	case []int8:
		return fmt.Sprint(d[i])
	case []uint8:
		return fmt.Sprint(d[i])
	}
	return "?"
}

func length(data any) int {
	switch d := data.(type) {
	case []float32:
		return len(d)
	case []float64:
		return len(d)
	case []complex64:
		return len(d)
	case []int:
		return len(d)
	case []int64:
		return len(d)
	case []int32:
		return len(d)
	case []int16:
		return len(d)
	case []int8:
		return len(d)
	case []uint8:
		return len(d)
	}
	return -1
}

// Every (source type, destination type) pair, at the edge values of both: the result is the reference's, element by element.
func TestCloneTensorDataToAtTheEdgesMatchesExactArithmetic(t *testing.T) {
	dts := []DataType{FP32, FP64, C64, INT, INT64, INT32, INT16, INT8, UINT8}
	for _, src := range sources() {
		for _, dt := range dts {
			got := CloneTensorDataTo(dt, src.data)
			if got == nil {
				t.Errorf("%s -> %v: nil", src.name, dt)
				continue
			}
			if length(got) != len(src.cells) {
				t.Errorf("%s -> %v: %d elements, want %d", src.name, dt, length(got), len(src.cells))
				continue
			}
			if src.name == "complex64" && dt == C64 { // same type: a copy, imaginary parts and all
				for i := range src.cells {
					if show(got, i) != show(src.data, i) {
						t.Errorf("complex64 -> complex64: element %d = %s, want %s", i, show(got, i), show(src.data, i))
					}
				}
				continue
			}
			bad := 0
			for i, c := range src.cells {
				if w, g := want(c, dt), show(got, i); w != g && bad < 3 {
					bad++
					t.Errorf("%s -> %v: element %d (source %s) = %s, want %s", src.name, dt, i, show(src.data, i), g, w)
				}
			}
		}
	}
}

// A pooled destination arrives dirty: a conversion must overwrite every element, not only the ones it is sure of.
func TestCloneTensorDataToOverwritesDirtyPoolBuffers(t *testing.T) {
	for round := 0; round < 3; round++ {
		dirty := MakeTensorData(FP32, 100).([]float32)
		for i := range dirty {
			dirty[i] = -777
		}
		ReleaseTensorData(dirty)
		src := make([]int8, 100)
		for i := range src {
			src[i] = int8(i)
		}
		got := CloneTensorDataTo(FP32, src).([]float32)
		for i, v := range got {
			if v != float32(i) {
				t.Fatalf("round %d: element %d = %v, want %d", round, i, v, i)
			}
		}
		ReleaseTensorData(got)
	}
}

// Sizes: empty in, empty out (not nil); the same length otherwise.
func TestCloneTensorDataToKeepsTheLength(t *testing.T) {
	for _, n := range []int{0, 1, 63, 64, 65, 1000} {
		got := CloneTensorDataTo(INT16, make([]float32, n))
		if got == nil || len(got.([]int16)) != n {
			t.Fatalf("%d elements: got %T of %v", n, got, length(got))
		}
	}
}
