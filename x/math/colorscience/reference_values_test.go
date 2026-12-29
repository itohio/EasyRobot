package colorscience

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Published white points: CIE 15:2004 Table T.3 (illuminants A, D50, D65; 1931 2° and 1964 10° observers) and
// CIE 15:2018 / ASTM E308 for the 3-decimal D65 values. Differences between the two are below 0.02.
var cieWhitePoints = []struct {
	name       string
	opts       []Option
	x, y, z    float32
	tolCompute float32 // tolerance of ComputeXYZ(perfect reflector) against the published value
}{
	{"D65 2°", []Option{WithObserver(Observer2Deg)}, 95.047, 100, 108.883, 0.02},
	{"D65 10°", nil, 94.811, 100, 107.304, 0.02},
	{"D50 2°", []Option{WithObserver(Observer2Deg), WithIlluminant("D50")}, 96.422, 100, 82.521, 0.03},
	{"D50 10°", []Option{WithIlluminant("D50")}, 96.720, 100, 81.427, 0.03},
	{"A 2°", []Option{WithObserver(Observer2Deg), WithIlluminant("A")}, 109.850, 100, 35.585, 0.02},
}

func flatSPD(lo, step float32, n int, v float32) SPD {
	wl, vals := vec.New(n), vec.New(n)
	for i := range wl {
		wl[i], vals[i] = lo+float32(i)*step, v
	}
	return mustSPD(wl, vals)
}

// A perfect reflector under an illuminant has the illuminant's white point as XYZ, whatever the input grid.
func TestComputeXYZ_PerfectReflectorIsTheWhitePoint(t *testing.T) {
	grids := []struct {
		name string
		spd  SPD
	}{
		{"1 nm 360-830", flatSPD(360, 1, 471, 1)},
		{"5 nm 380-780", flatSPD(380, 5, 81, 1)},
		{"10 nm 380-780", flatSPD(380, 10, 41, 1)},
		{"5 nm 400-700", flatSPD(400, 5, 61, 1)},
	}
	for _, c := range cieWhitePoints {
		cs, err := New(c.opts...)
		require.NoError(t, err, c.name)
		for _, g := range grids {
			xyz, err := cs.ComputeXYZ(g.spd.Matrix)
			require.NoError(t, err)
			assert.InDelta(t, c.x, xyz[0], float64(c.tolCompute), "%s %s X", c.name, g.name)
			assert.InDelta(t, c.y, xyz[1], 0.001, "%s %s Y", c.name, g.name)
			assert.InDelta(t, c.z, xyz[2], float64(c.tolCompute), "%s %s Z", c.name, g.name)
		}
	}
}

// Equal-energy light has chromaticity x = y = 1/3.
func TestComputeXYZ_EqualEnergyChromaticity(t *testing.T) {
	cs, err := New(WithObserver(Observer2Deg), WithIlluminantSPD(flatSPD(360, 1, 471, 1).Matrix), WithWhitePoint(WhitePointE))
	require.NoError(t, err)
	xyz, err := cs.ComputeXYZ(flatSPD(360, 1, 471, 1).Matrix)
	require.NoError(t, err)
	sum := xyz[0] + xyz[1] + xyz[2]
	assert.InDelta(t, 1.0/3, xyz[0]/sum, 1e-3)
	assert.InDelta(t, 1.0/3, xyz[1]/sum, 1e-3)
	assert.InDelta(t, 100, xyz[1], 0.001)
}

// A smooth spectrum sampled coarsely must give nearly the XYZ of the same spectrum sampled at 1 nm.
func TestComputeXYZ_CoarseSamplingMatchesFine(t *testing.T) {
	refl := func(wl float64) float32 { return float32(0.2 + 0.7*math.Exp(-0.5*math.Pow((wl-600)/50, 2))) }
	sample := func(lo, step float32, n int) SPD {
		wl, v := vec.New(n), vec.New(n)
		for i := range wl {
			wl[i] = lo + float32(i)*step
			v[i] = refl(float64(wl[i]))
		}
		return mustSPD(wl, v)
	}
	cs, err := New(WithObserver(Observer2Deg))
	require.NoError(t, err)
	fine, err := cs.ComputeXYZ(sample(360, 1, 471).Matrix)
	require.NoError(t, err)
	for _, g := range []struct {
		name string
		spd  SPD
		tol  float64
	}{{"5 nm", sample(360, 5, 95), 0.05}, {"10 nm", sample(360, 10, 48), 0.2}} {
		xyz, err := cs.ComputeXYZ(g.spd.Matrix)
		require.NoError(t, err)
		for i := range xyz {
			assert.InDelta(t, fine[i], xyz[i], g.tol, "%s component %d", g.name, i)
			t.Logf("%s component %d: %.4f vs fine %.4f (error %.4f)", g.name, i, xyz[i], fine[i], xyz[i]-fine[i])
		}
	}
}

// ToLAB: CIE 1976 L*a*b*, both branches of f (epsilon = 216/24389), references in double precision.
func TestXYZToLAB_ReferenceValues(t *testing.T) {
	wp := WhitePointD65_2
	cases := []struct {
		name string
		xyz  XYZ
		want [3]float32
	}{
		{"white", NewXYZ(95.047, 100, 108.883), [3]float32{100, 0, 0}},
		{"black", NewXYZ(0, 0, 0), [3]float32{0, 0, 0}},
		{"linear branch Y/Yn=0.005", NewXYZ(0.4752, 0.5, 0.5444), [3]float32{4.5165, -0.0014, 0.0002}},
		{"linear branch Y/Yn=0.008", NewXYZ(0.76, 0.8, 0.871), [3]float32{7.2264, -0.0154, 0.0009}},
		{"cube-root branch Y/Yn=0.02", NewXYZ(1.9, 2.0, 2.178), [3]float32{15.4872, -0.0224, -0.0028}},
		{"colour", NewXYZ(20, 30, 40), [3]float32{61.6542, -37.3213, -9.3531}},
		{"dark colour", NewXYZ(0.5, 0.6, 0.9), [3]float32{5.4198, -2.879, -3.5287}},
	}
	for _, c := range cases {
		got := c.xyz.ToLAB(wp)
		for i := range got {
			assert.InDelta(t, c.want[i], got[i], 0.01, "%s component %d", c.name, i)
		}
	}
}

func TestColorScience_WhitePointMatchesTheIlluminant(t *testing.T) {
	for _, c := range cieWhitePoints {
		cs, err := New(c.opts...)
		require.NoError(t, err, c.name)
		wp := cs.WhitePoint()
		assert.InDelta(t, c.x, wp[0], 0.02, "%s X", c.name)
		assert.InDelta(t, c.y, wp[1], 0.001, "%s Y", c.name)
		assert.InDelta(t, c.z, wp[2], 0.02, "%s Z", c.name)
	}
}

func TestDeltaE76_IsEuclideanInLAB(t *testing.T) {
	assert.InDelta(t, 5, DeltaE76(NewLAB(50, 10, -20), NewLAB(53, 14, -20)), 1e-5)
	assert.InDelta(t, 0, DeltaE76(NewLAB(50, 10, -20), NewLAB(50, 10, -20)), 0)
}

// Peaks finds Gaussian lines at their sample wavelength, in wavelength order, whatever the grid.
func TestSPDPeaks_GaussianLines(t *testing.T) {
	for _, step := range []float32{1, 5, 10} {
		n := int((780-380)/step) + 1
		wl, v := vec.New(n), vec.New(n)
		centers, amps := []float64{450, 550, 650}, []float64{1, 0.5, 0.8}
		for i := range wl {
			wl[i] = 380 + float32(i)*step
			var s float64
			for k, c := range centers {
				s += amps[k] * math.Exp(-0.5*math.Pow((float64(wl[i])-c)/12, 2))
			}
			v[i] = float32(s)
		}
		peaks := mustSPD(wl, v).Peaks(0, 0)
		require.Len(t, peaks, 3, "step %v", step)
		for k, p := range peaks {
			assert.Equal(t, float32(centers[k]), p.Wavelength, "step %v peak %d", step, k)
			assert.InDelta(t, amps[k], p.Value, 1e-5)
			assert.Equal(t, v[p.Index], p.Value)
		}
		// threshold drops the 0.5 line only
		assert.Len(t, mustSPD(wl, v).Peaks(0.6, 0), 2, "step %v", step)
	}
}
