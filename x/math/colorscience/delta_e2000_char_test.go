package colorscience

import (
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"testing"
)

func deltaE2000Pairs() [][2]LAB {
	pairs := [][2]LAB{
		{NewLAB(50, 0, 0), NewLAB(50, 0, 0)},    // both grey: no hue
		{NewLAB(50, 0, 0), NewLAB(60, 0, 0)},    // lightness only
		{NewLAB(50, 0, 0), NewLAB(50, 20, -10)}, // one grey
		{NewLAB(50, 20, -10), NewLAB(50, 0, 0)}, // the other grey
		{NewLAB(50, 10, -20), NewLAB(50, 10, -20)},
		{NewLAB(50, 10, -20), NewLAB(60, 15, -15)},
		{NewLAB(50, 40, 30), NewLAB(50, -40, 30)},  // hues 37 and 143
		{NewLAB(50, 40, 5), NewLAB(50, 40, -5)},    // hues 7 and 353: a difference over 180, sum of 360
		{NewLAB(50, 40, 7), NewLAB(50, 40, -14.5)}, // hues 10 and 340: a difference over 180, sum under 360
		{NewLAB(50, 40, -14.5), NewLAB(50, 40, 7)}, // the same swapped: the difference under -180
		{NewLAB(50, -40, 5), NewLAB(50, -40, -5)},  // hues 173 and 187
		{NewLAB(20, 80, 60), NewLAB(80, -80, -60)},
		{NewLAB(0, 0, 0), NewLAB(100, 0, 0)},
		{NewLAB(50, 100, 100), NewLAB(50, 100, 99)},
		{NewLAB(50, -90, 70), NewLAB(55, -80, 60)},
		{NewLAB(50, -10, 56), NewLAB(50, 5, -57)}, // hues 100 and -85: a difference of 185, just over the wrap
		{NewLAB(50, 5, -57), NewLAB(50, -10, 56)}, // and just under -180 the other way
	}
	r := rand.New(rand.NewPCG(2000, 94))
	for range 45 {
		l := func() LAB { return NewLAB(float32(r.IntN(101)), float32(r.IntN(201)-100), float32(r.IntN(201)-100)) }
		pairs = append(pairs, [2]LAB{l(), l()})
	}
	return pairs
}

func deltaE2000Golden() string {
	var b strings.Builder
	for _, p := range deltaE2000Pairs() {
		fmt.Fprintf(&b, "%v %v: %.3f %.3f\n", [3]float32(p[0]), [3]float32(p[1]), DeltaE2000(p[0], p[1]), DeltaE2000(p[1], p[0]))
	}
	return b.String()
}

// TestDeltaE2000Characterisation pins DeltaE2000 (both argument orders) on crafted pairs for each hue branch and on 45
// seeded random pairs, against testdata/delta_e2000.golden (set DELTAE_GOLDEN_UPDATE=1 to rewrite it after an intended
// change). Pinned defects, not endorsed: the formula is not CIEDE2000 (G is sqrt(C̄/(7C̄²+25²)) and Rc is
// 2·sqrt(C̄'⁷)/(C̄'²+25²), where the standard has C̄⁷/(C̄⁷+25⁷) in both), so the values differ from the published test data.
func TestDeltaE2000Characterisation(t *testing.T) {
	got := deltaE2000Golden()
	if os.Getenv("DELTAE_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/delta_e2000.golden", []byte(got), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/delta_e2000.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(got, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("DeltaE2000 differs from testdata/delta_e2000.golden:\n--- got ---\n%s--- want ---\n%s", got, want)
	}
}
