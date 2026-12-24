package eager

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unsafe"

	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// The golden test of Tensor.MatMulTransposed: what it returns, writes and panics with, for seeded inputs,
// held to what it did before the method was split into steps (testdata/golden_matmultransposed.txt;
// MATMUL_GOLDEN_UPDATE=1 rewrites it). A line holds, for one case: the dynamic type of the result, its
// shape, strides and an MD5 of its float32 bits; whether it shares storage with dst, and an MD5 of dst's
// buffer afterwards; whether the inputs are as they were; or the panic text.

// xs is a seeded xorshift32 stream: the same on every machine.
type xs uint32

func (x *xs) next() uint32 {
	v := uint32(*x)
	v ^= v << 13
	v ^= v >> 17
	v ^= v << 5
	*x = xs(v)
	return v
}

// values returns n float32 values from the seeded stream: halves from -8 to 8. Their products and the sums of
// up to a few thousand of them are exact in float32, so the results do not depend on whether the compiler fuses
// a multiply and an add (arm64 does, amd64 does not) and the golden file is the same on both.
func values(seed uint32, n int) []float32 {
	x := xs(seed*2654435761 + 7)
	out := make([]float32, n)
	for i := range out {
		out[i] = float32(int32(x.next()%33)-16) / 2
	}
	return out
}

func fill(seed uint32, shp ...int) Tensor {
	return FromFloat32(shape.NewShape(shp...), values(seed, shape.NewShape(shp...).Size()))
}

// garbage is a tensor of the shape full of values the result must overwrite (beta is 0: NaN must not survive).
func garbage(shp ...int) Tensor {
	n := shape.NewShape(shp...).Size()
	d := make([]float32, n)
	for i := range d {
		switch i % 3 {
		case 0:
			d[i] = float32(math.NaN())
		case 1:
			d[i] = float32(math.Inf(1))
		default:
			d[i] = 12345.5
		}
	}
	return FromFloat32(shape.NewShape(shp...), d)
}

// wrapped is a types.Tensor that is not an eager Tensor value (the method embeds one), so MatMulTransposed
// cannot use it as its result and copies into it.
type wrapped struct{ Tensor }

func bits(d []float32) string {
	h := md5.New()
	var b [4]byte
	for _, v := range d {
		binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
		h.Write(b[:])
	}
	return hex.EncodeToString(h.Sum(nil))[:12]
}

func f32(t types.Tensor) []float32 {
	if t == nil {
		return nil
	}
	d, _ := t.Data().([]float32)
	return d
}

func ptr(d []float32) unsafe.Pointer {
	if len(d) == 0 {
		return nil
	}
	return unsafe.Pointer(&d[0])
}

// run calls the method and describes the outcome.
func run(t, other types.Tensor, dst types.Tensor, ta, tb bool) string {
	return runWith(Tensor.MatMulTransposed, t, other, dst, ta, tb)
}

// runWith does the same with any function that multiplies, as the method does.
func runWith(matMul func(Tensor, types.Tensor, types.Tensor, bool, bool) types.Tensor, t, other types.Tensor, dst types.Tensor, ta, tb bool) (line string) {
	defer func() {
		if r := recover(); r != nil {
			line = fmt.Sprintf("panic: %v", r)
		}
	}()
	a, ok := t.(Tensor)
	if !ok {
		return "not an eager tensor"
	}
	before := bits(f32(a)) + "/" + bits(f32(other))
	dstBefore := ptr(f32(dst))
	res := matMul(a, dst, other, ta, tb)
	after := bits(f32(a)) + "/" + bits(f32(other))
	if res == nil {
		return fmt.Sprintf("ret=nil inputs-unchanged=%v", before == after)
	}
	var strides []int
	if res.Shape() != nil {
		strides = res.Strides(nil)
	}
	shares := dst != nil && ptr(f32(res)) != nil && ptr(f32(res)) == dstBefore
	dstState := "-"
	if dst != nil {
		dstState = bits(f32(dst))
	}
	return fmt.Sprintf("ret=%T shape=%v strides=%v dtype=%v data=%s shares-dst=%v dst=%s inputs-unchanged=%v",
		res, []int(res.Shape()), strides, res.DataType(), bits(f32(res)), shares, dstState, before == after)
}

type mmCase struct {
	name     string
	t, other types.Tensor
	dst      types.Tensor
	ta, tb   bool
}

var combos = []struct {
	name   string
	ta, tb bool
}{{"NN", false, false}, {"NT", false, true}, {"TN", true, false}, {"TT", true, true}}

// operands returns A and B for C (M x N) = op(A) (M x K) x op(B) (K x N), with batch dimensions in front.
func operands(seed uint32, batch []int, M, K, N int, ta, tb bool) (Tensor, Tensor) {
	ash, bsh := append(append([]int{}, batch...), M, K), append(append([]int{}, batch...), K, N)
	if ta {
		ash = append(append([]int{}, batch...), K, M)
	}
	if tb {
		bsh = append(append([]int{}, batch...), N, K)
	}
	return fill(seed, ash...), fill(seed+1000, bsh...)
}

func resultShape(batch []int, M, N int) []int { return append(append([]int{}, batch...), M, N) }

func goldenCases() []mmCase {
	var cs []mmCase
	add := func(c mmCase) { cs = append(cs, c) }

	// Every combination, over square, tall, wide, vector-like and blocked sizes (K at and off a multiple of 4).
	dims2D := [][3]int{{1, 1, 1}, {1, 5, 1}, {1, 1, 7}, {5, 1, 1}, {1, 9, 6}, {6, 9, 1}, {4, 4, 4}, {3, 8, 5}, {3, 4, 4}, {3, 5, 4}, {9, 3, 2}, {2, 3, 9},
		{5, 7, 11}, {8, 16, 8}, {13, 6, 17}, {33, 17, 29}, {70, 65, 66}, {2, 100, 2}}
	seed := uint32(1)
	for _, d := range dims2D {
		for _, c := range combos {
			seed++
			a, b := operands(seed, nil, d[0], d[1], d[2], c.ta, c.tb)
			add(mmCase{name: fmt.Sprintf("2D %s %dx%dx%d", c.name, d[0], d[1], d[2]), t: a, other: b, ta: c.ta, tb: c.tb})
		}
	}

	// Batched: one, several and nested batch dimensions.
	batches := [][]int{{1}, {3}, {2, 3}, {4}, {2, 2, 2}}
	bdims := [][3]int{{2, 3, 4}, {5, 5, 5}, {1, 7, 2}, {6, 4, 1}, {3, 4, 3}}
	for bi, batch := range batches {
		for di, d := range bdims {
			if (bi+di)%2 == 1 {
				continue
			}
			for _, c := range combos {
				seed++
				a, b := operands(seed, batch, d[0], d[1], d[2], c.ta, c.tb)
				add(mmCase{name: fmt.Sprintf("batched %v %s %dx%dx%d", batch, c.name, d[0], d[1], d[2]), t: a, other: b, ta: c.ta, tb: c.tb})
			}
		}
	}

	// Destinations: none, an eager Tensor of the result's shape, a *Tensor, another types.Tensor, shapes that differ,
	// an empty one, a strided view, with garbage in it. 2D and batched, every combination.
	for _, batch := range [][]int{nil, {3}, {2, 2}} {
		for _, d := range [][3]int{{4, 4, 4}, {3, 8, 5}, {1, 5, 1}} {
			for _, c := range combos {
				seed++
				a, b := operands(seed, batch, d[0], d[1], d[2], c.ta, c.tb)
				rs := resultShape(batch, d[0], d[2])
				tag := fmt.Sprintf("%v %s %dx%dx%d", batch, c.name, d[0], d[1], d[2])
				add(mmCase{name: "dst same shape, garbage, " + tag, t: a, other: b, dst: garbage(rs...), ta: c.ta, tb: c.tb})
				g := garbage(rs...)
				add(mmCase{name: "dst *Tensor, " + tag, t: a, other: b, dst: &g, ta: c.ta, tb: c.tb})
				add(mmCase{name: "dst other implementation, " + tag, t: a, other: b, dst: wrapped{garbage(rs...)}, ta: c.ta, tb: c.tb})
				bigger := append(append([]int{}, rs...), 1)
				add(mmCase{name: "dst of one more dimension, " + tag, t: a, other: b, dst: garbage(bigger...), ta: c.ta, tb: c.tb})
				wrong := append([]int{}, rs...)
				wrong[len(wrong)-1]++
				add(mmCase{name: "dst last dimension +1, " + tag, t: a, other: b, dst: garbage(wrong...), ta: c.ta, tb: c.tb})
				wrong2 := append([]int{}, rs...)
				wrong2[len(wrong2)-1], wrong2[len(wrong2)-2] = wrong2[len(wrong2)-2], wrong2[len(wrong2)-1]
				add(mmCase{name: "dst with the last two dimensions swapped, " + tag, t: a, other: b, dst: garbage(wrong2...), ta: c.ta, tb: c.tb})
				add(mmCase{name: "dst empty, " + tag, t: a, other: b, dst: Tensor{}, ta: c.ta, tb: c.tb})
				if len(batch) == 0 && d[0] > 1 && d[2] > 1 {
					base := garbage(d[2], d[0]) // the result's transpose as a strided view of this buffer
					view := Tensor{shape: shape.NewShape(d[0], d[2]), data: base.data, strides: []int{1, d[0]}}
					add(mmCase{name: "dst strided view, " + tag, t: a, other: b, dst: view, ta: c.ta, tb: c.tb})
				}
			}
		}
	}

	// Inputs that are views: strides and offsets are not looked at, the whole buffer is.
	for _, c := range combos {
		seed++
		a, b := operands(seed, nil, 4, 6, 5, c.ta, c.tb)
		as := Tensor{shape: a.shape, data: a.data, strides: []int{1, a.shape[0]}}
		add(mmCase{name: "A with strides " + c.name, t: as, other: b, ta: c.ta, tb: c.tb})
		bs := Tensor{shape: b.shape, data: b.data, strides: []int{1, b.shape[0]}}
		add(mmCase{name: "B with strides " + c.name, t: a, other: bs, ta: c.ta, tb: c.tb})
		ao := Tensor{shape: a.shape, data: append(values(5, 3), a.data.([]float32)...), offset: 3}
		add(mmCase{name: "A with an offset " + c.name, t: ao, other: b, ta: c.ta, tb: c.tb})
	}

	// Refusals: shapes, dimensions, batches, dtypes, nils.
	one, two, three := fill(1, 5), fill(2, 3, 4), fill(3, 2, 3, 4)
	add(mmCase{name: "1D x 2D", t: one, other: two})
	add(mmCase{name: "2D x 1D", t: two, other: one})
	add(mmCase{name: "1D x 1D", t: one, other: one})
	add(mmCase{name: "3D x 2D", t: three, other: fill(4, 4, 5)})
	add(mmCase{name: "2D x 3D", t: fill(4, 3, 4), other: fill(5, 2, 4, 5)})
	add(mmCase{name: "4D x 3D", t: fill(4, 2, 2, 3, 4), other: fill(5, 2, 4, 5)})
	add(mmCase{name: "batch mismatch", t: three, other: fill(4, 3, 4, 5)})
	add(mmCase{name: "batch mismatch, second dimension", t: fill(4, 2, 3, 3, 4), other: fill(5, 2, 2, 4, 5)})
	for _, c := range combos {
		add(mmCase{name: "K mismatch " + c.name, t: fill(1, 3, 4), other: fill(2, 5, 6), ta: c.ta, tb: c.tb})
		add(mmCase{name: "K mismatch batched " + c.name, t: fill(1, 2, 3, 4), other: fill(2, 2, 5, 6), ta: c.ta, tb: c.tb})
	}
	add(mmCase{name: "nil other", t: two, other: nil})
	add(mmCase{name: "empty other", t: two, other: Tensor{}})
	add(mmCase{name: "empty t", t: Tensor{}, other: two})
	for _, dt := range []types.DataType{types.FP64, types.INT32, types.INT8} {
		add(mmCase{name: fmt.Sprintf("t of %v", dt), t: New(dt, shape.NewShape(3, 4)), other: fill(1, 4, 2)})
		add(mmCase{name: fmt.Sprintf("other of %v", dt), t: fill(1, 3, 4), other: New(dt, shape.NewShape(4, 2))})
		add(mmCase{name: fmt.Sprintf("batched t of %v", dt), t: New(dt, shape.NewShape(2, 3, 4)), other: fill(1, 2, 4, 2)})
		add(mmCase{name: fmt.Sprintf("t of %v, shapes that do not fit", dt), t: New(dt, shape.NewShape(2, 3, 4)), other: fill(1, 4, 2)})
	}
	add(mmCase{name: "3D x 2D, float32 (shapes that do not fit)", t: three, other: fill(4, 4, 2), dst: garbage(2, 3, 2)})

	// Data is looked at before shapes, and dst's own dtype only when it is used.
	add(mmCase{name: "other of FP64, shapes that do not fit", t: three, other: New(types.FP64, shape.NewShape(4, 2))})
	add(mmCase{name: "other of FP64, batch mismatch", t: three, other: New(types.FP64, shape.NewShape(3, 4, 5))})
	add(mmCase{name: "dst of FP64, same shape", t: fill(1, 3, 4), other: fill(2, 4, 2), dst: New(types.FP64, shape.NewShape(3, 2))})
	add(mmCase{name: "dst of FP64, batched, same shape", t: three, other: fill(2, 2, 4, 2), dst: New(types.FP64, shape.NewShape(2, 3, 2))})
	add(mmCase{name: "dst of FP64, other shape", t: fill(1, 3, 4), other: fill(2, 4, 2), dst: New(types.FP64, shape.NewShape(3, 3))})
	add(mmCase{name: "dst a nil *Tensor", t: fill(1, 3, 4), other: fill(2, 4, 2), dst: (*Tensor)(nil)})

	// Matrices with no elements leave dst as it was.
	add(mmCase{name: "no rows", t: New(types.FP32, shape.NewShape(0, 3)), other: fill(2, 3, 2), dst: garbage(0, 2)})
	add(mmCase{name: "K is 0", t: New(types.FP32, shape.NewShape(3, 0)), other: New(types.FP32, shape.NewShape(0, 2)), dst: garbage(3, 2)})
	add(mmCase{name: "K is 0, batched", t: New(types.FP32, shape.NewShape(2, 3, 0)), other: New(types.FP32, shape.NewShape(2, 0, 2)), dst: garbage(2, 3, 2)})
	add(mmCase{name: "no batches", t: New(types.FP32, shape.NewShape(0, 2, 3)), other: New(types.FP32, shape.NewShape(0, 3, 2))})
	cs = append(cs, wrongInputCases(&seed)...)
	cs = append(cs, emptyMatrixCases(&seed)...)
	return cs
}

// dstKinds are the destinations a result can be asked to go to, for a result of shape rs.
func dstKinds(rs []int) []struct {
	name string
	make func() types.Tensor
} {
	rank1 := append(append([]int{}, rs...), 1)
	lastPlus := append([]int{}, rs...)
	lastPlus[len(lastPlus)-1]++
	return []struct {
		name string
		make func() types.Tensor
	}{
		{"no dst", func() types.Tensor { return nil }},
		{"dst eager", func() types.Tensor { return garbage(rs...) }},
		{"dst *Tensor", func() types.Tensor { g := garbage(rs...); return &g }},
		{"dst other implementation", func() types.Tensor { return wrapped{garbage(rs...)} }},
		{"dst rank+1", func() types.Tensor { return garbage(rank1...) }},
		{"dst last dimension +1", func() types.Tensor { return garbage(lastPlus...) }},
		{"dst empty", func() types.Tensor { return Tensor{} }},
	}
}

// wrongInputCases pair every kind of input the method refuses (a batch dimension, K, a rank or a data type that
// does not fit) and a good one with every kind of destination, batch depth and transposition: what is refused,
// and with which text, does not depend on where the result would have gone.
func wrongInputCases(seed *uint32) []mmCase {
	var cs []mmCase
	for _, batch := range [][]int{nil, {2}, {2, 2}} {
		for _, c := range combos {
			*seed++
			a, b := operands(*seed, batch, 3, 4, 2, c.ta, c.tb)
			rs := resultShape(batch, 3, 2)
			bad := []struct {
				name string
				t    types.Tensor
				o    types.Tensor
			}{{"fits", a, b}}
			sh := append([]int{}, b.shape...)
			if len(batch) > 0 {
				sh[0]++
				bad = append(bad, struct {
					name string
					t    types.Tensor
					o    types.Tensor
				}{"batch +1", a, fill(*seed+7, sh...)})
			}
			sh = append([]int{}, b.shape...)
			sh[len(sh)-2]++
			bad = append(bad, struct {
				name string
				t    types.Tensor
				o    types.Tensor
			}{"K +1", a, fill(*seed+7, sh...)})
			bad = append(bad, struct {
				name string
				t    types.Tensor
				o    types.Tensor
			}{"rank +1", a, fill(*seed+7, append([]int{2}, b.shape...)...)})
			if len(b.shape) > 2 {
				bad = append(bad, struct {
					name string
					t    types.Tensor
					o    types.Tensor
				}{"rank -1", a, fill(*seed+7, b.shape[1:]...)})
			}
			bad = append(bad, struct {
				name string
				t    types.Tensor
				o    types.Tensor
			}{"other FP64", a, New(types.FP64, b.shape)})
			bad = append(bad, struct {
				name string
				t    types.Tensor
				o    types.Tensor
			}{"t FP64", New(types.FP64, a.shape), b})
			for _, w := range bad {
				for _, d := range dstKinds(rs) {
					cs = append(cs, mmCase{name: fmt.Sprintf("%v %s, %s, %s", batch, c.name, w.name, d.name), t: w.t, other: w.o, dst: d.make(), ta: c.ta, tb: c.tb})
				}
			}
		}
	}
	return cs
}

// emptyMatrixCases multiply matrices with a zero, one or several rows, K or columns, and batches of zero, with no
// destination and with garbage in one: the result is empty, or dst is left as it was.
func emptyMatrixCases(seed *uint32) []mmCase {
	var cs []mmCase
	for _, batch := range [][]int{nil, {2}, {0}} {
		for _, M := range []int{0, 1, 3} {
			for _, K := range []int{0, 1, 3} {
				for _, N := range []int{0, 1, 3} {
					for _, c := range combos {
						*seed++
						a, b := operands(*seed, batch, M, K, N, c.ta, c.tb)
						name := fmt.Sprintf("%v %s %dx%dx%d", batch, c.name, M, K, N)
						cs = append(cs, mmCase{name: "empty, no dst, " + name, t: a, other: b, ta: c.ta, tb: c.tb})
						cs = append(cs, mmCase{name: "empty, dst eager, " + name, t: a, other: b, dst: garbage(resultShape(batch, M, N)...), ta: c.ta, tb: c.tb})
					}
				}
			}
		}
	}
	return cs
}

func TestMatMulTransposedGolden(t *testing.T) {
	var lines []string
	for i, c := range goldenCases() {
		lines = append(lines, fmt.Sprintf("%03d %s | %s", i, c.name, run(c.t, c.other, c.dst, c.ta, c.tb)))
	}
	path := filepath.Join("testdata", "golden_matmultransposed.txt")
	text := "# Tensor.MatMulTransposed on seeded inputs (MATMUL_GOLDEN_UPDATE=1 rewrites it)\n" + strings.Join(lines, "\n") + "\n"
	if os.Getenv("MATMUL_GOLDEN_UPDATE") != "" {
		if err := os.MkdirAll("testdata", 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(text), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Split(strings.TrimSuffix(string(b), "\n"), "\n")
	got := strings.Split(strings.TrimSuffix(text, "\n"), "\n")
	n := 0
	for i := 0; i < len(got) && i < len(want); i++ {
		if got[i] != want[i] {
			if n++; n <= 5 {
				t.Errorf("line %d:\n got %s\nwant %s", i+1, got[i], want[i])
			}
		}
	}
	if n > 5 {
		t.Errorf("... %d lines differ", n)
	}
	if len(got) != len(want) {
		t.Errorf("%d lines, golden has %d", len(got), len(want))
	}
}
