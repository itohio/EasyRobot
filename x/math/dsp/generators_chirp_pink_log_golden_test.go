package dsp

import (
	"bufio"
	"flag"
	"fmt"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/chewxy/math32"
)

// The golden file pins every sample PinkLogarithmicChirpGenerator.GenerateWithOp writes, so
// that the method can be split into steps without changing a bit of its output. Regenerate it
// only for an intended change of behaviour:
// go test -run TestPinkLogarithmicChirpGolden ./x/math/dsp -update
var updatePinkLogGolden = flag.Bool("update", false, "rewrite testdata/pink_log_chirp_golden.txt")

const pinkLogGoldenPath = "testdata/pink_log_chirp_golden.txt"

// pinkLogGoldenTolerance applies off arm64. math32.Sin, Exp and Pow are pure Go, and the arm64
// compiler fuses a*b+c where amd64 does not, so a sample can differ in its last bits there, and
// the phase accumulates the difference. The mutants this test is meant to catch change samples
// by 0.1 or more.
const pinkLogGoldenTolerance = 5e-3

type pinkLogCase struct {
	name string
	run  func() []float32
}

func setOp(d *float32, v float32) { *d = v }
func addOp(d *float32, v float32) { *d += v }
func mulOp(d *float32, v float32) { *d *= v }
func maxOp(d *float32, v float32) {
	if v > *d {
		*d = v
	}
}

// pinkLogRun makes one call and returns the buffer followed by the returned count.
func pinkLogRun(g *PinkLogarithmicChirpGenerator, dst []float32, reverse bool, op GeneratorAssignOp) []float32 {
	n := g.GenerateWithOp(dst, reverse, op)
	return append(append([]float32(nil), dst...), float32(n))
}

func filled(n int, v float32) []float32 {
	b := make([]float32, n)
	for i := range b {
		b[i] = v
	}
	return b
}

func ramp(n int, step float32) []float32 {
	b := make([]float32, n)
	for i := range b {
		b[i] = float32(i) * step
	}
	return b
}

func pinkLogCases() []pinkLogCase {
	one := func(sr, f0, f1, amp float32, n int, reverse bool) func() []float32 {
		return func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(sr, f0, f1, amp)
			return pinkLogRun(&g, make([]float32, n), reverse, setOp)
		}
	}
	return []pinkLogCase{
		{"forward up 100 to 3000 Hz at 8 kHz", one(8000, 100, 3000, 1, 256, false)},
		{"forward down 3000 to 100 Hz at 8 kHz", one(8000, 3000, 100, 1, 256, false)},
		{"forward amplitude 0.5", one(8000, 100, 3000, 0.5, 256, false)},
		// KNOWN DEFECT, pinned as it is: when f0 == f1 the phase step is omega*dt with omega already
		// 2*pi*f/sampleRate, so it is 2*pi*f/sampleRate^2 per sample (4.3e-5 rad at 440 Hz and 8 kHz,
		// not 0.3456) and the "tone" is nearly flat. The constant-frequency cases below pin that.
		{"forward constant frequency", one(8000, 440, 440, 1, 256, false)},
		{"forward long 20 Hz to 20 kHz at 48 kHz", one(48000, 20, 20000, 1, 8192, false)},
		{"forward 1 Hz to Nyquist", one(1000, 1, 500, 1, 512, false)},
		{"forward Nyquist down to 1 Hz", one(1000, 500, 1, 1, 512, false)},
		{"forward one sample", one(8000, 100, 3000, 1, 1, false)},
		{"forward two samples", one(8000, 100, 3000, 1, 2, false)},
		{"forward three samples", one(8000, 100, 3000, 1, 3, false)},
		{"reverse up 100 to 3000 Hz at 8 kHz", one(8000, 100, 3000, 1, 256, true)},
		{"reverse down 3000 to 100 Hz at 8 kHz", one(8000, 3000, 100, 1, 256, true)},
		{"reverse constant frequency", one(8000, 440, 440, 1, 256, true)},
		{"reverse long 20 Hz to 20 kHz at 48 kHz", one(48000, 20, 20000, 1, 8192, true)},
		{"reverse one sample", one(8000, 100, 3000, 1, 1, true)},
		{"reverse 1 Hz to Nyquist", one(1000, 1, 500, 1, 512, true)},
		{"forward in three calls carries phase and time", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			var out []float32
			for _, n := range []int{100, 37, 200} {
				out = append(out, pinkLogRun(&g, make([]float32, n), false, setOp)...)
			}
			return out
		}},
		{"constant frequency in three calls carries phase", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 440, 440, 1)
			var out []float32
			for _, n := range []int{50, 51, 52} {
				out = append(out, pinkLogRun(&g, make([]float32, n), false, setOp)...)
			}
			return out
		}},
		{"forward, reverse, forward: reverse advances time but not phase", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			out := pinkLogRun(&g, make([]float32, 64), false, setOp)
			out = append(out, pinkLogRun(&g, make([]float32, 64), true, setOp)...)
			out = append(out, pinkLogRun(&g, make([]float32, 64), false, setOp)...)
			return append(out, pinkLogRun(&g, make([]float32, 64), true, setOp)...)
		}},
		{"reverse twice starts from zero phase each time", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			out := pinkLogRun(&g, make([]float32, 80), true, setOp)
			return append(out, pinkLogRun(&g, make([]float32, 80), true, setOp)...)
		}},
		{"op set over garbage", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			return pinkLogRun(&g, filled(128, 7), false, setOp)
		}},
		{"op add onto a ramp, forward and reverse", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			out := pinkLogRun(&g, ramp(128, 0.25), false, addOp)
			return append(out, pinkLogRun(&g, ramp(128, 0.25), true, addOp)...)
		}},
		{"op multiply, forward and reverse", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			out := pinkLogRun(&g, filled(128, 1.5), false, mulOp)
			return append(out, pinkLogRun(&g, filled(128, 1.5), true, mulOp)...)
		}},
		{"op max, forward", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			return pinkLogRun(&g, filled(128, 0.1), false, maxOp)
		}},
		{"Generate and Add", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			a := make([]float32, 100)
			n := g.Generate(a)
			b := filled(100, 0.5)
			m := g.Add(b)
			return append(append(append(a, float32(n)), b...), float32(m))
		}},
		{"empty buffer", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
			out := pinkLogRun(&g, nil, false, setOp)
			// The state must not have moved: the next call starts at the beginning.
			return append(out, pinkLogRun(&g, make([]float32, 32), false, setOp)...)
		}},
		{"zero start frequency leaves the buffer alone", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 0, 3000, 1)
			return pinkLogRun(&g, filled(16, 7), false, setOp)
		}},
		{"negative end frequency leaves the buffer alone", func() []float32 {
			g := NewPinkLogarithmicChirpGenerator(8000, 100, -3000, 1)
			return pinkLogRun(&g, filled(16, 7), true, setOp)
		}},
		{"zero amplitude", one(8000, 100, 3000, 0, 64, false)},
	}
}

func writePinkLogGolden(t *testing.T, cases []pinkLogCase) {
	t.Helper()
	var b strings.Builder
	for _, c := range cases {
		s := c.run()
		fmt.Fprintf(&b, "case %s\n%d\n", c.name, len(s))
		for i, v := range s {
			if i > 0 {
				b.WriteByte(' ')
				if i%16 == 0 {
					b.WriteByte('\n')
				}
			}
			fmt.Fprintf(&b, "%08x", math32.Float32bits(v))
		}
		b.WriteByte('\n')
	}
	if err := os.WriteFile(pinkLogGoldenPath, []byte(b.String()), 0o644); err != nil {
		t.Fatal(err)
	}
}

func readPinkLogGolden(t *testing.T) map[string][]float32 {
	t.Helper()
	f, err := os.Open(pinkLogGoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	out := map[string][]float32{}
	sc := bufio.NewScanner(f)
	sc.Buffer(make([]byte, 1<<20), 1<<20)
	for sc.Scan() {
		name, ok := strings.CutPrefix(sc.Text(), "case ")
		if !ok {
			t.Fatalf("golden file: want a case line, got %q", sc.Text())
		}
		var n int
		sc.Scan()
		if _, err := fmt.Sscanf(sc.Text(), "%d", &n); err != nil {
			t.Fatal(err)
		}
		vals := make([]float32, 0, n)
		for len(vals) < n && sc.Scan() {
			for _, w := range strings.Fields(sc.Text()) {
				var bits uint32
				if _, err := fmt.Sscanf(w, "%x", &bits); err != nil {
					t.Fatal(err)
				}
				vals = append(vals, math32.Float32frombits(bits))
			}
		}
		if len(vals) != n {
			t.Fatalf("case %q: %d values, header says %d", name, len(vals), n)
		}
		out[name] = vals
	}
	if err := sc.Err(); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestPinkLogarithmicChirpGolden(t *testing.T) {
	cases := pinkLogCases()
	if *updatePinkLogGolden {
		writePinkLogGolden(t, cases)
		return
	}
	want := readPinkLogGolden(t)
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
			got := c.run()
			if len(got) != len(w) {
				t.Fatalf("%d values, golden %d", len(got), len(w))
			}
			bad := 0
			for i := range w {
				same := math32.Float32bits(got[i]) == math32.Float32bits(w[i])
				if !exact {
					same = math32.Abs(got[i]-w[i]) <= pinkLogGoldenTolerance
				}
				if !same {
					if bad < 5 {
						t.Errorf("value %d = %v (%08x), golden %v (%08x)", i, got[i], math32.Float32bits(got[i]), w[i], math32.Float32bits(w[i]))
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

// TestPinkLogarithmicChirpGoldenIsNotTrivial keeps the golden honest: a case that is meant to
// write a signal must have written one, so an all-zero or untouched golden cannot pass.
func TestPinkLogarithmicChirpGoldenIsNotTrivial(t *testing.T) {
	silent := map[string]bool{
		"empty buffer": false, // its second call writes
		"zero start frequency leaves the buffer alone":   true,
		"negative end frequency leaves the buffer alone": true,
		"zero amplitude": true,
	}
	for _, c := range pinkLogCases() {
		s := c.run()
		// Drop the count values (they are whole numbers; a signal sample is not, except by chance
		// at zero crossings): look for any sample that is neither 0, 7 nor a whole number.
		active := false
		for _, v := range s {
			if v != 0 && v != 7 && v != math32.Floor(v) {
				active = true
				break
			}
		}
		if silent[c.name] == active {
			t.Errorf("%s: active=%v, want %v", c.name, active, !silent[c.name])
		}
	}
}

// Generating allocates nothing, with a function literal or a named op.
func TestPinkLogarithmicChirpGenerateDoesNotAllocate(t *testing.T) {
	g := NewPinkLogarithmicChirpGenerator(8000, 100, 3000, 1)
	dst := make([]float32, 256)
	for _, reverse := range []bool{false, true} {
		if a := testing.AllocsPerRun(20, func() { g.GenerateWithOp(dst, reverse, setOp) }); a != 0 {
			t.Errorf("reverse=%v: %v allocations per call, want 0", reverse, a)
		}
	}
	if a := testing.AllocsPerRun(20, func() { g.Generate(dst); g.Add(dst) }); a != 0 {
		t.Errorf("Generate and Add: %v allocations per call, want 0", a)
	}
}
