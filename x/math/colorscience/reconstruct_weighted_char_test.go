package colorscience

import (
	"strings"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// rwFixture: two wavelengths; three sensors s1=[1,0] r=1, s2=[0,1] r=1, s3=[1,1] r=4 (inconsistent on purpose).
func rwFixture() (SPD, []SensorResponse) {
	wl := vec.Vector{400, 500}
	target := mustSPD(wl, vec.Vector{9, 9})
	mk := func(name string, resp vec.Vector, reading float32) SensorResponse {
		return SensorResponse{Name: name, Response: mustSPD(wl, resp).Matrix, Reading: reading}
	}
	return target, []SensorResponse{mk("s1", vec.Vector{1, 0}, 1), mk("s2", vec.Vector{0, 1}, 1), mk("s3", vec.Vector{1, 1}, 4)}
}

func near(a, b float32) bool {
	d := a - b
	return d < 1e-3 && d > -1e-3
}

func TestReconstructWeightedCharacterisation(t *testing.T) {
	t.Run("weights decide the compromise", func(t *testing.T) {
		target, sensors := rwFixture()
		w := vec.Vector{1, 1, 0.1}
		if err := target.ReconstructWeighted(sensors, w, false, 0); err != nil {
			t.Fatal(err)
		}
		// d/dx: (x-1) + 0.01(x+y-4) = 0 with x=y -> x = 1.04/1.02
		if v := target.Values(); !near(v[0], 1.0196079) || !near(v[1], 1.0196079) {
			t.Errorf("values = %v", v)
		}
		if w[0] != 1 || w[1] != 1 || w[2] != 0.1 {
			t.Errorf("max weight is 1 already; weights = %v", w)
		}
	})
	t.Run("weights are normalised by the max, in place", func(t *testing.T) {
		target, sensors := rwFixture()
		w := vec.Vector{10, 10, 1}
		if err := target.ReconstructWeighted(sensors, w, false, 0); err != nil {
			t.Fatal(err)
		}
		if v := target.Values(); !near(v[0], 1.0196079) || !near(v[1], 1.0196079) {
			t.Errorf("values = %v (same ratios as above)", v)
		}
		// pinned: the caller's weight vector is divided by its max
		if !near(w[0], 1) || !near(w[1], 1) || !near(w[2], 0.1) {
			t.Errorf("weights after call = %v", w)
		}
	})
	t.Run("damped", func(t *testing.T) {
		target, sensors := rwFixture()
		if err := target.ReconstructWeighted(sensors, vec.Vector{1, 1, 1}, true, 1); err != nil {
			t.Fatal(err)
		}
		// (S^T S + I) x = S^T r : [[3,1],[1,3]] x = [5,5] -> x = 1.25
		if v := target.Values(); !near(v[0], 1.25) || !near(v[1], 1.25) {
			t.Errorf("values = %v", v)
		}
	})
	t.Run("negative results are clamped to zero", func(t *testing.T) {
		target, sensors := rwFixture()
		sensors[0].Reading = -5
		sensors[1].Reading = -5
		sensors[2].Reading = -5
		if err := target.ReconstructWeighted(sensors, vec.Vector{1, 1, 1}, false, 0); err != nil {
			t.Fatal(err)
		}
		if v := target.Values(); v[0] != 0 || v[1] != 0 {
			t.Errorf("values = %v", v)
		}
	})
	fallbacks := map[string]vec.Vector{"nil": nil, "all zero": {0, 0, 0}, "wrong length": {1, 2}}
	for name, w := range fallbacks {
		t.Run("falls back to unweighted: "+name, func(t *testing.T) {
			target, sensors := rwFixture()
			if err := target.ReconstructWeighted(sensors, w, false, 0); err != nil {
				t.Fatal(err)
			}
			if v := target.Values(); !near(v[0], 5.0/3) || !near(v[1], 5.0/3) {
				t.Errorf("values = %v", v)
			}
		})
	}
	t.Run("a negative weight counts as zero for the all-zero test", func(t *testing.T) {
		target, sensors := rwFixture()
		if err := target.ReconstructWeighted(sensors, vec.Vector{-1, -2, 0}, false, 0); err != nil {
			t.Fatal(err)
		}
		if v := target.Values(); !near(v[0], 5.0/3) {
			t.Errorf("values = %v", v)
		}
	})
	t.Run("errors", func(t *testing.T) {
		target, sensors := rwFixture()
		cases := []struct {
			name string
			spd  SPD
			s    []SensorResponse
			want string
		}{
			{"nil matrix", SPD{}, sensors, "SPD matrix cannot be nil"},
			{"no sensors", target, nil, "at least one sensor response required"},
			{"nil response", target, []SensorResponse{{Name: "dead"}}, "sensor 0 (dead) has nil response"},
		}
		for _, tc := range cases {
			err := tc.spd.ReconstructWeighted(tc.s, vec.Vector{1}, false, 0)
			if err == nil || err.Error() != tc.want {
				t.Errorf("%s: err = %v, want %q", tc.name, err, tc.want)
			}
		}
		empty := mustSPD(vec.Vector{}, vec.Vector{})
		if err := empty.ReconstructWeighted(sensors, nil, false, 0); err == nil || err.Error() != "SPD wavelengths must not be empty" {
			t.Errorf("empty wavelengths: %v", err)
		}
		// all-zero sensors make the weighted normal matrix singular
		zero := []SensorResponse{{Name: "z", Response: mustSPD(vec.Vector{400, 500}, vec.Vector{0, 0}).Matrix, Reading: 1}}
		target, _ = rwFixture()
		if err := target.ReconstructWeighted(zero, vec.Vector{1}, false, 0); err == nil || !strings.HasPrefix(err.Error(), "failed to invert weighted matrix: ") {
			t.Errorf("singular: %v", err)
		}
		target, _ = rwFixture()
		if err := target.ReconstructWeighted(zero, vec.Vector{1}, true, 0); err == nil || !strings.HasPrefix(err.Error(), "failed to invert weighted regularized matrix: ") {
			t.Errorf("singular damped: %v", err)
		}
	})
}
