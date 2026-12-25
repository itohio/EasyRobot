package colorscience

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// computeXYZReport describes ComputeXYZ for every observer and a few illuminants on spectra of 2 rows (interpolated to
// the CMF grid) and 1 row (already on it), and for every refusal.
func computeXYZReport() string {
	var b strings.Builder
	wl := vec.NewFrom(400, 450, 500, 550, 600, 650, 700)
	spectra := map[string]vec.Vector{
		"smooth": vec.NewFrom(0.5, 0.6, 0.7, 0.65, 0.55, 0.5, 0.45),
		"flat":   vec.NewFrom(1, 1, 1, 1, 1, 1, 1),
		"red":    vec.NewFrom(0.05, 0.05, 0.1, 0.3, 0.8, 0.9, 0.9),
	}
	for _, obs := range []ObserverType{Observer2Deg, Observer10Deg} {
		for _, ill := range []string{"D65", "D50", "A"} {
			cs, err := New(WithObserver(obs), WithIlluminant(ill))
			if err != nil {
				fmt.Fprintf(&b, "observer %s illuminant %s: New: %v\n", obs, ill, err)
				continue
			}
			for _, name := range []string{"smooth", "flat", "red"} {
				xyz, err := cs.ComputeXYZ(NewSPD(wl, spectra[name]).Matrix)
				fmt.Fprintf(&b, "observer %s illuminant %s %s (2 rows): %.5g err=%v\n", obs, ill, name, [3]float32(xyz), err)
			}
			cmf := cs.cmf.WavelengthsValues()
			one := vec.New(cmf.Len())
			for i := range one {
				one[i] = 0.5
			}
			xyz, err := cs.ComputeXYZ(mat.Matrix{one})
			fmt.Fprintf(&b, "observer %s illuminant %s grey 0.5 on the CMF grid (1 row, %d values): %.5g err=%v\n", obs, ill, cmf.Len(), [3]float32(xyz), err)
		}
	}
	cs, _ := New(WithObserver(Observer2Deg))
	for _, c := range []struct {
		name string
		m    mat.Matrix
	}{
		{"nil slice", nil},
		{"zero rows", mat.Matrix{}},
		{"three rows", mat.New(3, 4)},
		{"one row of the wrong length", mat.Matrix{vec.NewFrom(1, 2, 3)}},
		{"two rows of different lengths", mat.Matrix{vec.NewFrom(400, 500, 600), vec.NewFrom(1, 2)}},
	} {
		xyz, err := cs.ComputeXYZ(c.m)
		fmt.Fprintf(&b, "%s: %v err=%v\n", c.name, [3]float32(xyz), err)
	}
	xyz, err := cs.ComputeXYZ(nil)
	fmt.Fprintf(&b, "nil interface: %v err=%v\n", [3]float32(xyz), err)
	return b.String()
}

// TestComputeXYZCharacterisation pins ComputeXYZ against testdata/compute_xyz.golden (set COMPUTEXYZ_GOLDEN_UPDATE=1 to
// rewrite it after an intended change), under a 20 s deadline. Pinned defect, not endorsed: with the default 10°
// observer the result contains NaN (a known problem of its CMF data; TestComputeXYZ fails on it); the 2° observer gives
// numbers.
func TestComputeXYZCharacterisation(t *testing.T) {
	got := make(chan string, 1)
	go func() { got <- computeXYZReport() }()
	var report string
	select {
	case report = <-got:
	case <-time.After(20 * time.Second):
		t.Fatal("did not finish within 20s")
	}
	if os.Getenv("COMPUTEXYZ_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/compute_xyz.golden", []byte(report), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/compute_xyz.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(report, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("ComputeXYZ differs from testdata/compute_xyz.golden:\n--- got ---\n%s--- want ---\n%s", report, want)
	}
}
