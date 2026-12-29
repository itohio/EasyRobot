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

// reconstructReport runs SPD.Reconstruct on the cases below and describes what each call did: its error, or the values
// it left in the SPD.
func reconstructReport() string {
	wl := vec.Vector{400, 450, 500, 550}
	mk := func(name string, wls, resp vec.Vector, reading float32) SensorResponse {
		return SensorResponse{Name: name, Response: mustSPD(wls, resp).Matrix, Reading: reading}
	}
	fresh := func() SPD { return mustSPD(vec.Vector{400, 450, 500, 550}, vec.Vector{9, 9, 9, 9}) }
	square := []SensorResponse{ // as many sensors as wavelengths
		mk("a", wl, vec.Vector{1, 0, 0, 0}, 1), mk("b", wl, vec.Vector{0, 1, 0, 0}, 2),
		mk("c", wl, vec.Vector{0, 0, 1, 0}, 3), mk("d", wl, vec.Vector{0, 0, 0, 1}, 4),
	}
	tall := append(slices.Clone(square), mk("e", wl, vec.Vector{1, 1, 1, 1}, 12)) // more sensors than wavelengths, inconsistent
	wide := []SensorResponse{mk("a", wl, vec.Vector{1, 1, 0, 0}, 2), mk("b", wl, vec.Vector{0, 0, 1, 1}, 6)}
	g3 := vec.Vector{400, 500, 550}
	coarse := []SensorResponse{ // sensor curves on a coarser grid, interpolated to the target's; full rank
		mk("a", g3, vec.Vector{1, 0, 0}, 1), mk("b", g3, vec.Vector{0, 1, 0}, 2),
		mk("c", g3, vec.Vector{0, 0, 1}, 3), mk("d", wl, vec.Vector{0, 1, 0, 0}, 5),
	}
	negative := []SensorResponse{
		mk("a", wl, vec.Vector{1, 0, 0, 0}, -1), mk("b", wl, vec.Vector{0, 1, 0, 0}, 2),
		mk("c", wl, vec.Vector{0, 0, 1, 0}, -3), mk("d", wl, vec.Vector{0, 0, 0, 1}, 4),
	}
	var b strings.Builder
	run := func(name string, spd SPD, sensors []SensorResponse, damped bool, lambda float32) {
		err := spd.Reconstruct(sensors, damped, lambda)
		fmt.Fprintf(&b, "%s: err=%v", name, err)
		if spd.Matrix != nil && err == nil {
			for _, v := range spd.Values() {
				fmt.Fprintf(&b, " %.5g", v)
			}
		}
		b.WriteByte('\n')
	}
	run("square", fresh(), square, false, 0)
	run("tall inconsistent", fresh(), tall, false, 0)
	run("wide (fewer sensors than wavelengths)", fresh(), wide, false, 0)
	run("coarse sensor grids", fresh(), coarse, false, 0)
	run("negatives clamped", fresh(), negative, false, 0)
	run("damped lambda 0.5", fresh(), tall, true, 0.5)
	run("damped lambda 2", fresh(), wide, true, 2)
	run("damped lambda 0 on a singular system", fresh(), wide, true, 0)
	run("damped negative lambda is squared", fresh(), tall, true, -0.5)
	run("nil matrix", SPD{}, square, false, 0)
	run("no sensors", fresh(), nil, false, 0)
	run("empty wavelengths", mustSPD(vec.Vector{}, vec.Vector{}), square, false, 0)
	run("values shorter than wavelengths", SPD{Matrix: mat.Matrix{{400, 450, 500, 550}, {1, 2}}}, square, false, 0)
	run("all-zero wavelengths", SPD{Matrix: mat.New(2, 4)}, square, false, 0)
	nilResp := slices.Clone(square)
	nilResp[2].Response = nil
	run("nil response", fresh(), nilResp, false, 0)
	return b.String()
}

// TestSPDReconstructCharacterisation pins SPD.Reconstruct against testdata/reconstruct.golden (set
// RECONSTRUCT_GOLDEN_UPDATE=1 to rewrite it after an intended change): exactly determined, over- and under-determined
// systems, sensor curves on other wavelength grids, negative results clamped to zero, damped least squares and every
// refusal. The call runs under a 20 s deadline.
func TestSPDReconstructCharacterisation(t *testing.T) {
	got := make(chan string, 1)
	go func() { got <- reconstructReport() }()
	var report string
	select {
	case report = <-got:
	case <-time.After(20 * time.Second):
		t.Fatal("did not finish within 20s")
	}
	if os.Getenv("RECONSTRUCT_GOLDEN_UPDATE") != "" {
		if err := os.WriteFile("testdata/reconstruct.golden", []byte(report), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile("testdata/reconstruct.golden")
	if err != nil {
		t.Fatal(err)
	}
	if g, w := strings.Split(report, "\n"), strings.Split(string(want), "\n"); !slices.Equal(g, w) {
		t.Errorf("Reconstruct differs from testdata/reconstruct.golden:\n--- got ---\n%s--- want ---\n%s", report, want)
	}
}
