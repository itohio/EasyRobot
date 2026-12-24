package eager

import (
	"bufio"
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/chewxy/math32"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// The golden file pins what Tensor.Conv2DTransposed returns or panics with, so that the method
// can be split into steps without changing anything it does. Regenerate it only for an intended
// change of behaviour: go test -run TestConv2DTransposedGolden ./x/math/tensor/eager -update
var updateConvGolden = flag.Bool("update", false, "rewrite testdata/conv2d_transposed_golden.txt")

const convGoldenPath = "testdata/conv2d_transposed_golden.txt"

// convGoldenTolerance applies off arm64: the fp32 kernel may be compiled with fused multiply-add
// there and not elsewhere. A wrong output differs by far more.
const convGoldenTolerance = 1e-4

type convOut struct {
	nilResult bool
	panicMsg  string
	shape     []int
	data      []float32
	sameAsDst bool // the returned tensor is dst itself
}

type convCase struct {
	name string
	run  func() convOut
}

func seeded(seed int64, n int) []float32 {
	r := rand.New(rand.NewSource(seed))
	d := make([]float32, n)
	for i := range d {
		d[i] = r.Float32()*2 - 1
	}
	return d
}

func f32t(seed int64, dims ...int) Tensor {
	sh := shape.NewShape(dims...)
	return FromFloat32(sh, seeded(seed, sh.Size()))
}

// capture runs f and records its result tensor, or the panic it ended with.
func capture(dst types.Tensor, f func() types.Tensor) (out convOut) {
	defer func() {
		if r := recover(); r != nil {
			out = convOut{panicMsg: fmt.Sprint(r)}
		}
	}()
	res := f()
	if res == nil {
		return convOut{nilResult: true}
	}
	out.shape = append([]int(nil), res.Shape()...)
	out.data = append([]float32(nil), res.Data().([]float32)...)
	out.sameAsDst = dst != nil && !IsNil(dst) && &res.Data().([]float32)[0] == &dst.Data().([]float32)[0]
	return out
}

func convCases() []convCase {
	type cfg struct {
		batch, inC, outC, h, w, kh, kw int
		stride, pad                    []int
	}
	run := func(c cfg, bias func(outC int) types.Tensor) func() convOut {
		return func() convOut {
			in := f32t(1, c.batch, c.inC, c.h, c.w)
			k := f32t(2, c.inC, c.outC, c.kh, c.kw)
			var b types.Tensor
			if bias != nil {
				b = bias(c.outC)
			}
			return capture(nil, func() types.Tensor { return in.Conv2DTransposed(nil, k, b, c.stride, c.pad) })
		}
	}
	vecBias := func(outC int) types.Tensor { return f32t(3, outC) }
	scalarBias := func(v float32) func(int) types.Tensor {
		return func(int) types.Tensor { return FromFloat32(shape.NewShape(), []float32{v}) }
	}
	one := []int{1, 1}
	var cases []convCase
	add := func(name string, f func() convOut) { cases = append(cases, convCase{name, f}) }

	// Shapes: strides, padding, kernels, channels, batches, odd sizes.
	for _, c := range []struct {
		name string
		c    cfg
	}{
		{"stride 1 pad 0, 2x2 kernel, 1 channel", cfg{1, 1, 1, 3, 3, 2, 2, one, []int{0, 0}}},
		{"stride 1 pad 1, 3x3 kernel, 1 channel", cfg{1, 1, 1, 5, 5, 3, 3, one, one}},
		{"stride 2 pad 0, 3x3 kernel", cfg{1, 1, 1, 4, 4, 3, 3, []int{2, 2}, []int{0, 0}}},
		{"stride 2 pad 1, 3x3 kernel, 3 channels in and out", cfg{1, 3, 3, 5, 5, 3, 3, []int{2, 2}, one}},
		{"3 in channels, 2 out channels, batch 3", cfg{3, 3, 2, 4, 4, 3, 3, one, one}},
		{"odd input 5x7, rectangular kernel 2x3, stride [1 2] pad [1 0]", cfg{1, 2, 2, 5, 7, 2, 3, []int{1, 2}, []int{1, 0}}},
		{"stride [2 1] pad [0 1], rectangular kernel 3x2", cfg{2, 1, 3, 4, 6, 3, 2, []int{2, 1}, []int{0, 1}}},
		{"1x1 input", cfg{1, 3, 2, 1, 1, 3, 3, one, []int{0, 0}}},
		{"1x1 kernel", cfg{2, 2, 2, 4, 5, 1, 1, one, []int{0, 0}}},
		{"batch 4, 1x1 input and 1x1 kernel", cfg{4, 1, 1, 1, 1, 1, 1, one, []int{0, 0}}},
		{"stride 3 larger than the kernel", cfg{1, 1, 1, 3, 3, 2, 2, []int{3, 3}, []int{0, 0}}},
		{"padding as large as the kernel allows", cfg{1, 1, 1, 6, 6, 3, 3, one, []int{2, 2}}},
		// The next case ends in a runtime index panic from a negative output size, not a message of
		// its own; it is pinned only so that it stays a panic.
		{"padding too large for the output", cfg{1, 1, 1, 2, 2, 2, 2, one, []int{3, 3}}},
		{"zero batch", cfg{0, 1, 1, 3, 3, 2, 2, one, []int{0, 0}}},
		{"zero out channels", cfg{1, 1, 0, 3, 3, 2, 2, one, []int{0, 0}}},
	} {
		c := c
		add(c.name+": no bias", run(c.c, nil))
		if c.c.outC > 0 && c.c.batch > 0 {
			add(c.name+": vector bias", run(c.c, vecBias))
		}
	}
	base := cfg{2, 2, 3, 4, 4, 3, 3, []int{2, 2}, one}
	add("empty bias tensor is no bias", run(base, func(int) types.Tensor { return Empty(types.FP32) }))
	add("scalar bias 2.5", run(base, scalarBias(2.5)))
	add("scalar bias 0 is skipped", run(base, scalarBias(0)))
	add("scalar bias with no data", run(base, func(int) types.Tensor {
		return Tensor{shape: shape.NewShape(), data: []float32{}}
	}))
	add("scalar bias, stride 1", run(cfg{1, 1, 2, 3, 3, 2, 2, one, []int{0, 0}}, scalarBias(-1)))
	add("bias of the wrong length", run(base, func(int) types.Tensor { return f32t(3, 5) }))
	add("bias 2D", run(base, func(int) types.Tensor { return f32t(3, 3, 1) }))

	// Destination: exact shape, output padding, reuse, and every way it can be wrong.
	withDst := func(c cfg, dstDims []int, bias types.Tensor, prefill float32) func() convOut {
		return func() convOut {
			in := f32t(1, c.batch, c.inC, c.h, c.w)
			k := f32t(2, c.inC, c.outC, c.kh, c.kw)
			sh := shape.NewShape(dstDims...)
			buf := make([]float32, sh.Size())
			for i := range buf {
				buf[i] = prefill
			}
			dst := FromFloat32(sh, buf)
			return capture(dst, func() types.Tensor { return in.Conv2DTransposed(dst, k, bias, c.stride, c.pad) })
		}
	}
	s2 := cfg{1, 2, 2, 3, 3, 3, 3, []int{2, 2}, one} // base output (3-1)*2-2+3 = 5
	add("dst of the exact shape, overwritten from garbage", withDst(s2, []int{1, 2, 5, 5}, nil, 9))
	add("dst with output padding 1 on both axes", withDst(s2, []int{1, 2, 6, 6}, nil, 9))
	add("dst with output padding on height only", withDst(s2, []int{1, 2, 6, 5}, nil, 9))
	add("dst with output padding on width only", withDst(s2, []int{1, 2, 5, 6}, nil, 9))
	add("dst with output padding and vector bias", withDst(s2, []int{1, 2, 6, 6}, f32t(3, 2), 9))
	add("dst with output padding and scalar bias", withDst(s2, []int{1, 2, 6, 6}, FromFloat32(shape.NewShape(), []float32{1.5}), 9))
	add("dst with output padding, rectangular stride", withDst(cfg{1, 1, 1, 3, 4, 2, 2, []int{3, 2}, []int{0, 0}}, []int{1, 1, 9, 9}, nil, 9))
	// Base output 5 high and 7 wide, so the two axes cannot be mixed up.
	wide := cfg{1, 1, 1, 3, 4, 3, 3, []int{2, 2}, one}
	add("non-square: dst with width padding only", withDst(wide, []int{1, 1, 5, 8}, nil, 9))
	add("non-square: dst with height padding only", withDst(wide, []int{1, 1, 6, 7}, nil, 9))
	add("non-square: dst with both paddings", withDst(wide, []int{1, 1, 6, 8}, nil, 9))
	add("non-square: dst with the sizes swapped is too small", withDst(wide, []int{1, 1, 7, 5}, nil, 9))
	add("dst padding equal to stride is refused", withDst(s2, []int{1, 2, 7, 5}, nil, 9))
	add("dst width padding equal to stride is refused", withDst(s2, []int{1, 2, 5, 7}, nil, 9))
	add("dst smaller than the base output", withDst(s2, []int{1, 2, 4, 5}, nil, 9))
	add("dst width smaller than the base output", withDst(s2, []int{1, 2, 5, 4}, nil, 9))
	add("dst with the wrong batch", withDst(s2, []int{2, 2, 5, 5}, nil, 9))
	add("dst with the wrong channels", withDst(s2, []int{1, 3, 5, 5}, nil, 9))
	add("dst not 4D", withDst(s2, []int{2, 5, 5}, nil, 9))
	add("dst of the exact shape with stride 1", withDst(cfg{1, 1, 1, 3, 3, 2, 2, one, []int{0, 0}}, []int{1, 1, 4, 4}, nil, 9))
	add("empty dst is a new tensor", func() convOut {
		in := f32t(1, 1, 1, 3, 3)
		k := f32t(2, 1, 1, 2, 2)
		return capture(nil, func() types.Tensor { return in.Conv2DTransposed(Empty(types.FP32), k, nil, one, []int{0, 0}) })
	})

	// Early returns and refused inputs.
	add("empty input returns nil", func() convOut {
		k := f32t(2, 1, 1, 2, 2)
		return capture(nil, func() types.Tensor { return Tensor{}.Conv2DTransposed(nil, k, nil, one, one) })
	})
	add("nil kernel returns nil", func() convOut {
		in := f32t(1, 1, 1, 3, 3)
		return capture(nil, func() types.Tensor { return in.Conv2DTransposed(nil, nil, nil, one, one) })
	})
	add("kernel without a shape returns nil", func() convOut {
		in := f32t(1, 1, 1, 3, 3)
		return capture(nil, func() types.Tensor { return in.Conv2DTransposed(nil, Empty(types.FP32), nil, one, one) })
	})
	bad := func(inDims, kDims []int, stride, pad []int) func() convOut {
		return func() convOut {
			in := f32t(1, inDims...)
			k := f32t(2, kDims...)
			return capture(nil, func() types.Tensor { return in.Conv2DTransposed(nil, k, nil, stride, pad) })
		}
	}
	add("input not 4D", bad([]int{3, 3}, []int{1, 1, 2, 2}, one, one))
	add("input 3D", bad([]int{1, 3, 3}, []int{1, 1, 2, 2}, one, one))
	add("kernel not 4D", bad([]int{1, 1, 3, 3}, []int{2, 2}, one, one))
	add("kernel in channels do not match", bad([]int{1, 2, 3, 3}, []int{3, 1, 2, 2}, one, one))
	add("stride of one element", bad([]int{1, 1, 3, 3}, []int{1, 1, 2, 2}, []int{1}, one))
	add("stride of three elements", bad([]int{1, 1, 3, 3}, []int{1, 1, 2, 2}, []int{1, 1, 1}, one))
	add("padding of one element", bad([]int{1, 1, 3, 3}, []int{1, 1, 2, 2}, one, []int{1}))
	add("nil stride", bad([]int{1, 1, 3, 3}, []int{1, 1, 2, 2}, nil, one))
	add("input not 4D is refused before the stride", bad([]int{3, 3}, []int{1, 1, 2, 2}, nil, nil))
	add("stride is checked before padding", bad([]int{1, 1, 3, 3}, []int{1, 1, 2, 2}, []int{1}, []int{1}))
	add("float64 input is unsupported", func() convOut {
		in := New(types.FP64, shape.NewShape(1, 1, 3, 3))
		k := New(types.FP64, shape.NewShape(1, 1, 2, 2))
		return capture(nil, func() types.Tensor { return in.Conv2DTransposed(nil, k, nil, one, []int{0, 0}) })
	})
	add("int32 input is unsupported", func() convOut {
		in := New(types.INT32, shape.NewShape(1, 1, 3, 3))
		k := New(types.INT32, shape.NewShape(1, 1, 2, 2))
		return capture(nil, func() types.Tensor { return in.Conv2DTransposed(nil, k, nil, one, []int{0, 0}) })
	})
	return cases
}

func writeConvGolden(t *testing.T, cases []convCase) {
	t.Helper()
	var b strings.Builder
	for _, c := range cases {
		o := c.run()
		fmt.Fprintf(&b, "case %s\n", c.name)
		switch {
		case o.panicMsg != "":
			fmt.Fprintf(&b, "panic %s\n", strings.ReplaceAll(o.panicMsg, "\n", " "))
		case o.nilResult:
			b.WriteString("nil\n")
		default:
			fmt.Fprintf(&b, "result %v dst=%v %d\n", o.shape, o.sameAsDst, len(o.data))
			for i, v := range o.data {
				if i > 0 {
					b.WriteByte(' ')
					if i%16 == 0 {
						b.WriteByte('\n')
					}
				}
				fmt.Fprintf(&b, "%08x", math32.Float32bits(v))
			}
			if len(o.data) > 0 {
				b.WriteByte('\n')
			}
		}
	}
	if err := os.WriteFile(convGoldenPath, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

type convGolden struct {
	header string // "panic ...", "nil" or "result [...] dst=... n"
	data   []float32
}

func readConvGolden(t *testing.T) map[string]convGolden {
	t.Helper()
	f, err := os.Open(convGoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	out := map[string]convGolden{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		name, ok := strings.CutPrefix(sc.Text(), "case ")
		if !ok {
			t.Fatalf("golden file: want a case line, got %q", sc.Text())
		}
		sc.Scan()
		g := convGolden{header: sc.Text()}
		if strings.HasPrefix(g.header, "result ") {
			var n int
			fields := strings.Fields(g.header)
			fmt.Sscanf(fields[len(fields)-1], "%d", &n)
			for len(g.data) < n && sc.Scan() {
				for _, w := range strings.Fields(sc.Text()) {
					var bits uint32
					if _, err := fmt.Sscanf(w, "%x", &bits); err != nil {
						t.Fatal(err)
					}
					g.data = append(g.data, math32.Float32frombits(bits))
				}
			}
			if len(g.data) != n {
				t.Fatalf("case %q: %d values, header says %d", name, len(g.data), n)
			}
		}
		out[name] = g
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestConv2DTransposedGolden(t *testing.T) {
	cases := convCases()
	if *updateConvGolden {
		writeConvGolden(t, cases)
		return
	}
	want := readConvGolden(t)
	if len(want) != len(cases) {
		t.Fatalf("golden file has %d cases, the test has %d", len(want), len(cases))
	}
	exact := runtime.GOARCH == "arm64"
	for _, c := range cases {
		c := c
		t.Run(c.name, func(t *testing.T) {
			w, ok := want[c.name]
			if !ok {
				t.Fatalf("no golden case %q", c.name)
			}
			o := c.run()
			var header string
			switch {
			case o.panicMsg != "":
				header = "panic " + strings.ReplaceAll(o.panicMsg, "\n", " ")
			case o.nilResult:
				header = "nil"
			default:
				header = fmt.Sprintf("result %v dst=%v %d", o.shape, o.sameAsDst, len(o.data))
			}
			if header != w.header {
				t.Fatalf("got %q\nwant %q", header, w.header)
			}
			bad := 0
			for i := range w.data {
				same := math32.Float32bits(o.data[i]) == math32.Float32bits(w.data[i])
				if !exact {
					same = math32.Abs(o.data[i]-w.data[i]) <= convGoldenTolerance
				}
				if !same {
					if bad < 5 {
						t.Errorf("value %d = %v (%08x), golden %v (%08x)", i, o.data[i], math32.Float32bits(o.data[i]), w.data[i], math32.Float32bits(w.data[i]))
					}
					bad++
				}
			}
			if bad > 0 {
				t.Errorf("%d values differ", bad)
			}
		})
	}
}

// TestConv2DTransposedGoldenIsNotTrivial keeps the golden honest: the cases that compute
// something must have produced nonzero output, and the refused ones must have panicked.
func TestConv2DTransposedGoldenIsNotTrivial(t *testing.T) {
	results, panics, nils := 0, 0, 0
	for _, c := range convCases() {
		o := c.run()
		switch {
		case o.panicMsg != "":
			panics++
		case o.nilResult:
			nils++
		default:
			results++
			nz := false
			for _, v := range o.data {
				if v != 0 {
					nz = true
				}
			}
			if !nz && len(o.data) > 0 {
				t.Errorf("%s: all %d output values are zero", c.name, len(o.data))
			}
		}
	}
	if results < 30 || panics < 15 || nils != 3 {
		t.Errorf("%d results, %d panics, %d nils: the case list lost its mix", results, panics, nils)
	}
}

// Conv2DTransposed allocates the result tensor and its shape, and nothing per element.
func TestConv2DTransposedAllocations(t *testing.T) {
	in := f32t(1, 2, 3, 8, 8)
	k := f32t(2, 3, 4, 3, 3)
	bias := f32t(3, 4)
	stride, pad := []int{2, 2}, []int{1, 1}
	dst := New(types.FP32, shape.NewShape(2, 4, 15, 15))
	t.Logf("allocations per call: no dst %v, with dst %v",
		testing.AllocsPerRun(20, func() { in.Conv2DTransposed(nil, k, bias, stride, pad) }),
		testing.AllocsPerRun(20, func() { in.Conv2DTransposed(dst, k, bias, stride, pad) }))
}
