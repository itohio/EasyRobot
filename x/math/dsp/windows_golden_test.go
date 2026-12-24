package dsp

import (
	"flag"
	"fmt"
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
)

const windowsGoldenFile = "testdata/windows_golden.txt"

var updateWindowsGolden = flag.Bool("update-windows", false, "rewrite "+windowsGoldenFile)

// windowGoldenCases is every window type, the types below and above the known ones (which leave the
// data alone), over lengths 1, 2 and 16 and the parameters Gaussian and Tukey take.
func windowGoldenCases() (cases []string, run func(i int) string) {
	type c struct {
		typ   WindowType
		param float32
		n     int
	}
	var all []c
	types := []WindowType{-1}
	for typ := Rectangular; typ <= Tukey; typ++ {
		types = append(types, typ)
	}
	types = append(types, Tukey+1, 1000)
	for _, typ := range types {
		for _, p := range []float32{0, 0.3, 2.5} {
			for _, n := range []int{1, 2, 16} {
				all = append(all, c{typ, p, n})
				cases = append(cases, fmt.Sprintf("type=%d param=%v n=%d", typ, p, n))
			}
		}
	}
	return cases, func(i int) string {
		k := all[i]
		data := make([]float32, k.n)
		for j := range data {
			data[j] = 1 + 0.25*float32(j) // not all ones: a window that overwrites differs from one that multiplies
		}
		applyWindow(data, WindowParams{Type: k.typ, Param: k.param})
		var b strings.Builder
		for _, v := range data {
			fmt.Fprintf(&b, " %08x", math.Float32bits(v))
		}
		return b.String()
	}
}

// windowGoldenTol is how far a result may be from the golden: the golden was written on arm64, which
// fuses multiply-adds, and amd64 rounds the last bits of the same expression differently. A wrong
// window, a swapped entry or a wrong parameter is far outside it.
const windowGoldenTol = 1e-5

// applyWindow gives the golden values for every window type, length and parameter (to the last bits
// that differ by architecture), and leaves the data of an unknown type exactly alone.
func TestApplyWindowGolden(t *testing.T) {
	names, run := windowGoldenCases()
	var got strings.Builder
	for i, name := range names {
		fmt.Fprintf(&got, "%s:%s\n", name, run(i))
	}
	if *updateWindowsGolden {
		if err := os.WriteFile(windowsGoldenFile, []byte(got.String()), 0o644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(windowsGoldenFile)
	if err != nil {
		t.Fatal(err)
	}
	gl, wl := strings.Split(got.String(), "\n"), strings.Split(string(want), "\n")
	if len(gl) != len(wl) {
		t.Fatalf("%d cases, golden has %d", len(gl), len(wl))
	}
	for i := range wl {
		gh, gv, _ := strings.Cut(gl[i], ":")
		wh, wv, _ := strings.Cut(wl[i], ":")
		gf, wf := strings.Fields(gv), strings.Fields(wv)
		if gh != wh || len(gf) != len(wf) {
			t.Errorf("case %d\n got %s\nwant %s", i, gl[i], wl[i])
			continue
		}
		for j := range wf {
			gb, err := strconv.ParseUint(gf[j], 16, 32)
			if err != nil {
				t.Fatalf("case %d: %v", i, err)
			}
			wb, err := strconv.ParseUint(wf[j], 16, 32)
			if err != nil {
				t.Fatalf("case %d: %v", i, err)
			}
			g, w := math.Float32frombits(uint32(gb)), math.Float32frombits(uint32(wb))
			if math.IsNaN(float64(w)) { // a window of one sample divides 0 by 0 (kept as it is); NaN's sign differs by architecture
				if !math.IsNaN(float64(g)) {
					t.Errorf("case %d (%s) sample %d: got %v, golden NaN", i, names[i], j, g)
				}
				continue
			}
			if d := math.Abs(float64(g) - float64(w)); !(d <= windowGoldenTol*math.Max(1, math.Abs(float64(w)))) {
				t.Errorf("case %d (%s) sample %d: got %v, golden %v", i, names[i], j, g, w)
			}
		}
	}
}

// An unknown window type leaves the data untouched, as it always has.
func TestApplyWindowUnknownTypeLeavesDataAlone(t *testing.T) {
	for _, typ := range []WindowType{-1, Tukey + 1, 1 << 20} {
		data := []float32{1, 2, 3, 4}
		applyWindow(data, WindowParams{Type: typ, Param: 0.5})
		for i, v := range data {
			if v != float32(i+1) {
				t.Errorf("type %d changed data[%d] to %v", typ, i, v)
			}
		}
	}
}

func TestApplyWindowAllocatesNothing(t *testing.T) {
	data := make([]float32, 64)
	for typ := Rectangular; typ <= Tukey; typ++ {
		if n := testing.AllocsPerRun(20, func() { applyWindow(data, WindowParams{Type: typ, Param: 0.5}) }); n != 0 {
			t.Errorf("type %d: %v allocations, want 0", typ, n)
		}
	}
}

func BenchmarkApplyWindow(b *testing.B) {
	data := make([]float32, 64)
	for _, typ := range []WindowType{Rectangular, Hann, Tukey} {
		b.Run(fmt.Sprint(typ), func(b *testing.B) {
			p := WindowParams{Type: typ, Param: 0.5}
			for i := 0; i < b.N; i++ {
				applyWindow(data, p)
			}
		})
	}
}

// Every WindowType up to Tukey has a window in the table (a constant added without one would be a nil call).
func TestWindowTableHasAnEntryForEveryType(t *testing.T) {
	if len(windowFuncs) != int(Tukey)+1 {
		t.Fatalf("%d table entries for %d window types", len(windowFuncs), int(Tukey)+1)
	}
	for typ, f := range windowFuncs {
		if f == nil {
			t.Errorf("window type %d has no table entry", typ)
		}
	}
}
