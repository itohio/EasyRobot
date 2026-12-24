package fast

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"flag"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

// The evaluators' outputs over a fixed input sweep, for every named size, are recorded and must not change: the default
// build and the fasttables build read their tables through different sources (source_rt.go, source_flash.go), and the
// tables are bit-identical (TestGeneratedTablesAreBitIdentical), so one record serves both builds.
//
// The evaluators that are plain table reads or integer arithmetic (Table and the fixed-point ones) are recorded as a hash,
// bit for bit; it is the same on arm64 and amd64. Lerp, Exp and Log interpolate in float32, and arm64 fuses the multiply
// and the add where amd64 does not, so their outputs differ by an ulp or two between the two: they are recorded as values
// in testdata/interpolated.txt and compared within evalTol. Both records were made on darwin/arm64 with the default build.

var updateEvaluators = flag.Bool("update-evaluators", false, "rewrite testdata/interpolated.txt and log the exact hash")

const (
	evalTol          = 2e-6 // relative to max(1, |want|); a wrong table entry or index is off by 1e-4 or more
	interpolatedFile = "testdata/interpolated.txt"
	exactEvalsWant   = "3ffe82dd573ff8b8d64901037e2cc0cf"
)

// sweeps are the fixed inputs: float32 radians, the exp and log arguments, and the fixed-point arguments.
func sweeps() (angles, exps, logs []float32, qs []int32) {
	// Only finite, in-range inputs: float32 to int32 of a NaN, an infinity or an out-of-range value is implementation-defined
	// and differs between arm64 and amd64.
	angles = []float32{0, float32(math.Copysign(0, -1)), 100, -100}
	exps = []float32{0, 1, -1, 0.5, 0.999999, 1.000001, 30, -30}
	logs = []float32{1, 2, 0.5, 1.5, 1.999999, 1e-30, 1e30}
	for i := 0; i <= 200; i++ {
		angles = append(angles, float32(-9+18*float64(i)/200))
	}
	for i := 0; i <= 100; i++ {
		exps = append(exps, float32(-4+8*float64(i)/100))
		logs = append(logs, float32(math.Exp(-8+16*float64(i)/100)))
	}
	for i := int32(-3000); i <= 3000; i++ {
		qs = append(qs, i*997, i*65537)
	}
	qs = append(qs, 0, math.MaxInt32, math.MinInt32, 1<<16, -1<<16, 1<<30)
	return
}

// exactEvals hashes the outputs that are the same to the bit on every architecture.
func exactEvals() string {
	angles, _, _, qs := sweeps()
	h := md5.New()
	var b [4]byte
	put := func(v uint32) {
		binary.LittleEndian.PutUint32(b[:], v)
		h.Write(b[:])
	}
	for _, n := range fsizes {
		tb := NewTable(n)
		for _, x := range angles {
			s, c := tb.SinCos(x)
			put(math.Float32bits(tb.Sin(x)))
			put(math.Float32bits(tb.Cos(x)))
			put(math.Float32bits(s))
			put(math.Float32bits(c))
		}
		tq, lq, eq, gq := NewTableQ15(n), NewLerpQ15(n), NewExpQ16(n), NewLogQ16(n)
		for _, a := range qs {
			s, c := tq.SinCos(a)
			put(uint32(tq.Sin(a)))
			put(uint32(tq.Cos(a)))
			put(uint32(s))
			put(uint32(c))
			s, c = lq.SinCos(a)
			put(uint32(lq.Sin(a)))
			put(uint32(lq.Cos(a)))
			put(uint32(s))
			put(uint32(c))
			put(uint32(eq.Call(a)))
			put(uint32(gq.Call(uint32(a))))
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

// interpolated returns the Lerp, Exp and Log outputs: per size, Sin, Cos and SinCos (both) of Lerp over the angles, then Exp
// and Log over their arguments.
func interpolated() []float32 {
	angles, exps, logs, _ := sweeps()
	var out []float32
	for _, n := range fsizes {
		lp, ex, lg := NewLerp(n), NewExp(n), NewLog(n)
		for _, x := range angles {
			s, c := lp.SinCos(x)
			out = append(out, lp.Sin(x), lp.Cos(x), s, c)
		}
		for _, x := range exps {
			out = append(out, ex.Call(x))
		}
		for _, x := range logs {
			out = append(out, lg.Call(x))
		}
	}
	return out
}

func TestEvaluatorsExactGolden(t *testing.T) {
	got := exactEvals()
	if *updateEvaluators {
		t.Logf("exact hash: %s", got)
	}
	if got != exactEvalsWant {
		t.Errorf("Table and fixed-point outputs hash %s, recorded %s", got, exactEvalsWant)
	}
}

func TestEvaluatorsInterpolatedGolden(t *testing.T) {
	got := interpolated()
	if *updateEvaluators {
		var sb strings.Builder
		for i, v := range got {
			fmt.Fprintf(&sb, "%08x", math.Float32bits(v))
			if i%8 == 7 || i == len(got)-1 {
				sb.WriteByte('\n')
			} else {
				sb.WriteByte(' ')
			}
		}
		if err := os.WriteFile(interpolatedFile, []byte(sb.String()), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	b, err := os.ReadFile(interpolatedFile)
	if err != nil {
		t.Fatal(err)
	}
	fields := strings.Fields(string(b))
	if len(fields) != len(got) {
		t.Fatalf("%s holds %d values, the sweep has %d", interpolatedFile, len(fields), len(got))
	}
	for i, v := range got {
		bits, err := strconv.ParseUint(fields[i], 16, 32)
		if err != nil {
			t.Fatalf("%s value %d: %v", interpolatedFile, i, err)
		}
		want := math.Float32frombits(uint32(bits))
		if d := math.Abs(float64(v) - float64(want)); !(d <= evalTol*math.Max(1, math.Abs(float64(want)))) {
			t.Fatalf("output %d: got %v, recorded %v", i, v, want)
		}
	}
}
