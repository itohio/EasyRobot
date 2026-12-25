package colorscience

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// Each shape is exp(-0.5·|d/σ|ⁿ) (n = 2, 4, 6), which is one half at |d| = σ·(2 ln 2)^(1/n), so FWHM = 2σ·(2 ln 2)^(1/n):
// 2.3548σ, 2.1702σ and 2.1119σ. FilterSPDFromChannel must therefore give one half a half FWHM from the centre.
func TestFilterSPDFromChannelIsOneHalfAtHalfTheFWHM(t *testing.T) {
	const centre, fwhm = 550, 40
	wl := vec.NewFrom(centre-fwhm/2, centre, centre+fwhm/2)
	for _, c := range []struct {
		shape FilterShapeModel
		name  string
		tol   float32 // the Gaussian and n=4 factors are rounded (2.355, 2.176): half-maximum is 0.5 to within tol
	}{
		{FilterShapeGaussian, "Gaussian", 0.001},
		{FilterShapeSuperGaussian4, "SuperGaussian4", 0.005},
		{FilterShapeSuperGaussian6, "SuperGaussian6", 0.001},
	} {
		spd := FilterSPDFromChannel(SensorChannel{CenterWL: centre, FWHM: fwhm, FilterShape: int(c.shape)}, wl)
		v := spd.Values()
		if v[1] < 0.9999 || v[1] > 1.0001 {
			t.Errorf("%s: response at the centre = %v, want 1", c.name, v[1])
		}
		for _, i := range []int{0, 2} {
			if d := v[i] - 0.5; d > c.tol || d < -c.tol {
				t.Errorf("%s: response %v nm from the centre = %v, want 0.5 (the FWHM is %v nm)", c.name, float32(fwhm)/2, v[i], float32(fwhm))
			}
		}
	}
}
