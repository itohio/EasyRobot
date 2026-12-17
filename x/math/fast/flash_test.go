package fast

import (
	"crypto/md5"
	"encoding/binary"
	"encoding/hex"
	"math"
	"testing"
)

// builders is what the default build's constructors run; generated is what tables_gen.go holds. The two must agree to the bit.
type tableFuncs struct {
	sin, exp, log func(Size) []float32
	sinQ15        func(Size) []int16
	expQ30        func(Size) []uint32
	logQ16        func(Size) []uint16
}

var builders = tableFuncs{sinTable, expTable, logTable, sinTableQ15, expTableQ30, logTableQ16}
var generated = tableFuncs{genSin, genExp, genLog, genSinQ15, genExpQ30, genLogQ16}

// tablesMD5 hashes every table of every named size, in a fixed order, as little-endian stored values: the same bytes on every
// architecture whose math.Sin, math.Exp2 and math.Log1p give the same float64 (arm64 and amd64 are compared, see below).
func tablesMD5(f tableFuncs) string {
	h := md5.New()
	var b [4]byte
	for _, n := range fsizes {
		for _, v := range f.sin(n) {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			h.Write(b[:])
		}
		for _, v := range f.exp(n) {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			h.Write(b[:])
		}
		for _, v := range f.log(n) {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(v))
			h.Write(b[:])
		}
		for _, v := range f.sinQ15(n) {
			binary.LittleEndian.PutUint16(b[:], uint16(v))
			h.Write(b[:2])
		}
		for _, v := range f.expQ30(n) {
			binary.LittleEndian.PutUint32(b[:], v)
			h.Write(b[:])
		}
		for _, v := range f.logQ16(n) {
			binary.LittleEndian.PutUint16(b[:], v)
			h.Write(b[:2])
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

// tablesMD5Want is the hash over the run-time tables of the four named sizes, recorded on darwin/arm64 and checked on
// darwin/amd64 (arm64's math.Exp is assembly, so the two architectures are not the same code path): both must give it.
const tablesMD5Want = "777d6ce847a6d54d60fa753adec94438"

func TestGeneratedTablesAreBitIdentical(t *testing.T) {
	for _, n := range fsizes {
		sameBits32(t, "sin", n, generated.sin(n), builders.sin(n))
		sameBits32(t, "exp", n, generated.exp(n), builders.exp(n))
		sameBits32(t, "log", n, generated.log(n), builders.log(n))
		sameInts(t, "sinQ15", n, generated.sinQ15(n), builders.sinQ15(n))
		sameInts(t, "expQ30", n, generated.expQ30(n), builders.expQ30(n))
		sameInts(t, "logQ16", n, generated.logQ16(n), builders.logQ16(n))
	}
}

func sameBits32(t *testing.T, name string, n Size, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s %d: %d generated entries, %d built", name, n, len(got), len(want))
		return
	}
	for i := range want {
		if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
			t.Errorf("%s %d [%d]: generated %08x, built %08x", name, n, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			return
		}
	}
}

func sameInts[T int16 | uint16 | uint32](t *testing.T, name string, n Size, got, want []T) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s %d: %d generated entries, %d built", name, n, len(got), len(want))
		return
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("%s %d [%d]: generated %d, built %d", name, n, i, got[i], want[i])
			return
		}
	}
}

func TestTablesMD5(t *testing.T) {
	if got := tablesMD5(builders); got != tablesMD5Want {
		t.Errorf("run-time tables hash %s, recorded %s", got, tablesMD5Want)
	}
	if got := tablesMD5(generated); got != tablesMD5Want {
		t.Errorf("generated tables hash %s, recorded %s", got, tablesMD5Want)
	}
}
