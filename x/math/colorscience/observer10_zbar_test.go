package colorscience

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// The expected values below are rows of the CIE file CIE_xyz_1964_10deg.csv of DOI 10.25039/CIE.DS.sqksu2n5
// (https://files.cie.co.at/Publications-datasets/CIE_xyz_1964_10deg.csv, md5 6140e032f9326d88c5a0959b29b4d8f3), and the
// CIE metadata of the same dataset says z̄₁₀ is defined for 360-559 nm and extrapolated by zero:
//
//	"zbar_10(lambda)" ... "wavelength_first": 360, "wavelength_last": 559
//	"extrapolationMethod": "zero"
//
// (https://files.cie.co.at/Publications-datasets/CIE_xyz_1964_10deg.csv_metadata.json).

// TestObserver10DegZBar: the 10° z̄ is the CIE's for 360-559 nm and zero above, with no NaN anywhere.
func TestObserver10DegZBar(t *testing.T) {
	withDeadline(t, func() {
		cmf, err := LoadCMF(Observer10Deg)
		if err != nil {
			t.Fatal(err)
		}
		wl, z := cmf.WavelengthsValues(), cmf.ZBarValues()
		if len(wl) != 471 || len(z) != 471 {
			t.Fatalf("%d wavelengths, %d z̄ values; want 471 (360-830 nm at 1 nm)", len(wl), len(z))
		}
		want := map[float32]float32{360: 0.000000535027, 400: 0.0860109, 500: 0.218502, 559: 0.000047}
		for i, w := range wl {
			switch {
			case z[i] != z[i] || math.IsInf(float64(z[i]), 0):
				t.Errorf("z̄(%g nm) = %v, want a number", w, z[i])
			case w >= 560 && z[i] != 0:
				t.Errorf("z̄(%g nm) = %v, want 0 above the defined range", w, z[i])
			}
			if v, ok := want[w]; ok && z[i] != v {
				t.Errorf("z̄(%g nm) = %v, want the CIE value %v", w, z[i], v)
			}
		}
	})
}

// TestComputeXYZ10DegFinite: a flat 100 % reflector under D65 with the default 10° observer gives a finite XYZ with Y = 100
// and Z near the D65/10° white point (the repo's WhitePointD65_10, within 0.5 %).
func TestComputeXYZ10DegFinite(t *testing.T) {
	withDeadline(t, func() {
		cs, err := New()
		if err != nil {
			t.Fatal(err)
		}
		wl := cs.cmf.WavelengthsValues()
		ones := vec.New(len(wl))
		for i := range ones {
			ones[i] = 1
		}
		flat := mustSPD(wl, ones)
		xyz, err := cs.ComputeXYZ(flat.Matrix)
		if err != nil {
			t.Fatal(err)
		}
		wp := WhitePointD65_10
		for i, name := range []string{"X", "Y", "Z"} {
			if v := xyz[i]; v != v || math.Abs(float64(v-wp[i])) > 0.005*float64(wp[i]) {
				t.Errorf("%s = %v, want near %v (finite)", name, v, wp[i])
			}
		}
	})
}
