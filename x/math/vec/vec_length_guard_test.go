package vec

import (
	"flag"
	"fmt"
	"math/rand"
	"os"
	"runtime"
	"strings"
	"testing"

	"github.com/chewxy/math32"
)

// panicOf returns what f panicked with, or "" if it did not.
func panicOf(f func()) (msg string) {
	defer func() {
		if r := recover(); r != nil {
			msg = fmt.Sprint(r)
		}
	}()
	f()
	return ""
}

// Axis, Theta, Conjugate, Roll, Pitch and Yaw all refuse a vector that is too short with the same
// kind of message, instead of an index-out-of-range panic from inside the arithmetic.
func TestVectorQuaternionAccessorsRefuseAShortVector(t *testing.T) {
	methods := []struct {
		name string
		min  int
		call func(v Vector)
	}{
		{"Axis", 3, func(v Vector) { v.Axis() }},
		{"Theta", 4, func(v Vector) { v.Theta() }},
		{"Conjugate", 3, func(v Vector) { v.Conjugate() }},
		{"Roll", 4, func(v Vector) { v.Roll() }},
		{"Pitch", 4, func(v Vector) { v.Pitch() }},
		{"Yaw", 4, func(v Vector) { v.Yaw() }},
	}
	for _, m := range methods {
		want := fmt.Sprintf("vec.Vector.%s: requires length >= %d", m.name, m.min)
		for _, n := range []int{0, 1, m.min - 1} {
			if got := panicOf(func() { m.call(make(Vector, n)) }); got != want {
				t.Errorf("%s on a vector of length %d: panic %q, want %q", m.name, n, got, want)
			}
		}
		for _, n := range []int{m.min, 5} {
			if got := panicOf(func() { m.call(make(Vector, n)) }); got != "" {
				t.Errorf("%s on a vector of length %d panicked: %q", m.name, n, got)
			}
		}
	}
}

var updateRPYGolden = flag.Bool("update", false, "rewrite testdata/roll_pitch_yaw_golden.txt")

const rpyGoldenPath = "testdata/roll_pitch_yaw_golden.txt"

// rpyInputs are 500 seeded length-4 vectors, not normalised, so that Pitch also meets values
// outside [-1, 1] (NaN).
func rpyInputs() []Vector {
	r := rand.New(rand.NewSource(37))
	vs := make([]Vector, 500)
	for i := range vs {
		vs[i] = Vector{r.Float32()*2 - 1, r.Float32()*2 - 1, r.Float32()*2 - 1, r.Float32()*2 - 1}
	}
	return vs
}

// Roll, Pitch and Yaw of a length-4 vector are what they were before the guard, bit for bit on
// arm64 (the golden was made from the code without the guard). Off arm64 the arithmetic may be
// fused differently, so the comparison allows 1e-5.
func TestVectorRollPitchYawValuesAreUnchanged(t *testing.T) {
	vs := rpyInputs()
	if *updateRPYGolden {
		var b strings.Builder
		for _, v := range vs {
			fmt.Fprintf(&b, "%08x %08x %08x\n", math32.Float32bits(v.Roll()), math32.Float32bits(v.Pitch()), math32.Float32bits(v.Yaw()))
		}
		if err := os.WriteFile(rpyGoldenPath, []byte(b.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	data, err := os.ReadFile(rpyGoldenPath)
	if err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(strings.TrimSpace(string(data)), "\n")
	if len(lines) != len(vs) {
		t.Fatalf("golden has %d lines, want %d", len(lines), len(vs))
	}
	exact := runtime.GOARCH == "arm64"
	nan := 0
	for i, v := range vs {
		var wr, wp, wy uint32
		if _, err := fmt.Sscanf(lines[i], "%x %x %x", &wr, &wp, &wy); err != nil {
			t.Fatal(err)
		}
		for _, c := range []struct {
			name     string
			got      float32
			wantBits uint32
		}{{"Roll", v.Roll(), wr}, {"Pitch", v.Pitch(), wp}, {"Yaw", v.Yaw(), wy}} {
			want := math32.Float32frombits(c.wantBits)
			if want != want {
				nan++
			}
			switch {
			case want != want && c.got != c.got:
			case exact && math32.Float32bits(c.got) != c.wantBits:
				t.Errorf("%v %s = %v (%08x), golden %v (%08x)", v, c.name, c.got, math32.Float32bits(c.got), want, c.wantBits)
			case !exact && math32.Abs(c.got-want) > 1e-5:
				t.Errorf("%v %s = %v, golden %v", v, c.name, c.got, want)
			}
		}
	}
	if nan == 0 {
		t.Error("no NaN Pitch in the inputs: the golden no longer covers the out-of-range asin")
	}
}

func TestVectorRollPitchYawDoNotAllocate(t *testing.T) {
	v := Vector{0.1, 0.2, 0.3, 0.9}
	var sink float32
	if a := testing.AllocsPerRun(100, func() { sink += v.Roll() + v.Pitch() + v.Yaw() }); a != 0 {
		t.Errorf("%v allocations per call, want 0", a)
	}
	_ = sink
}
