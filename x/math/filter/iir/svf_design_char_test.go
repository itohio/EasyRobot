package iir

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
)

// designCases are (fc, q, fs) triples that reach every part of DesignSVF: the cutoff and Q clamps, the exponent search
// from low to high cutoffs, and several sample rates.
var designCases = [][3]float64{
	{1, ButterworthQ, 48000}, {0.1, ButterworthQ, 48000}, {-5, ButterworthQ, 48000},
	{20, ButterworthQ, 48000}, {100, ButterworthQ, 48000}, {440, ButterworthQ, 48000}, {1000, ButterworthQ, 48000},
	{4000, ButterworthQ, 48000}, {8000, ButterworthQ, 48000}, {16000, ButterworthQ, 48000}, {20160, ButterworthQ, 48000},
	{20161, ButterworthQ, 48000}, {30000, ButterworthQ, 48000},
	{1000, 0.5, 48000}, {1000, 0.3, 48000}, {1000, 1, 48000}, {1000, 1.2, 48000}, {1000, 3, 48000},
	{100, 1.2, 48000}, {16000, 1.2, 48000}, {20000, 0.5, 48000},
	{100, ButterworthQ, 44100}, {5000, ButterworthQ, 44100},
	{100, ButterworthQ, 96000}, {30000, 1, 96000}, {1, ButterworthQ, 8000}, {3000, 0.9, 8000},
}

func designLines() string {
	var b strings.Builder
	for _, c := range designCases {
		fmt.Fprintf(&b, "fc=%g q=%g fs=%g: %+v\n", c[0], c[1], c[2], DesignSVF(c[0], c[1], c[2]))
	}
	return b.String()
}

// TestDesignSVFCharacterisation pins DesignSVF's result for each case against testdata/svf_design.golden (set
// SVF_GOLDEN_UPDATE=1 to rewrite it after an intended change), and that the design allocates nothing.
func TestDesignSVFCharacterisation(t *testing.T) {
	got := designLines()
	if os.Getenv("SVF_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/svf_design.golden", []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/svf_design.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(got, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("DesignSVF differs from testdata/svf_design.golden:\n--- got ---\n%s--- want ---\n%s", got, want)
	}
	if n := testing.AllocsPerRun(20, func() { DesignSVF(1000, ButterworthQ, 48000) }); n != 0 {
		t.Errorf("DesignSVF allocates %v times, want 0", n)
	}
}
