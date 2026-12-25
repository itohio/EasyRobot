package dsp

import (
	"fmt"
	"math"
	"math/rand"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/tensor"
	"github.com/itohio/EasyRobot/x/math/tensor/types"
	"github.com/itohio/EasyRobot/x/math/vec"
	"github.com/itohio/EasyRobot/x/types/shape"
)

// refMoments is RMS, mean and population variance (divided by n) of x in float64, the variance by the two-pass
// formula, which does not cancel.
func refMoments(x []float64) (rms, mean, variance float64) {
	var sum, sq float64
	for _, v := range x {
		sum += v
		sq += v * v
	}
	n := float64(len(x))
	mean = sum / n
	for _, v := range x {
		variance += (v - mean) * (v - mean)
	}
	return math.Sqrt(sq / n), mean, variance / n
}

type measureCase struct {
	n       int
	off, sd float64
}

var measureCases = []measureCase{{1, 0, 1}, {10, 0, 1}, {1000, 1000, 0.1}, {1000, 30000, 0.01}, {100, 1000.3, 0}, {1000000, 0.5, 0.3}}

func checkMeasure(t *testing.T, m MeasurementResult, x []float64) {
	t.Helper()
	rms, mean, variance := refMoments(x)
	if d := math.Abs(float64(m.RMS)-rms) / rms; d > 1e-6 {
		t.Errorf("RMS = %v, want %v (relative %g)", m.RMS, rms, d)
	}
	if d := math.Abs(float64(m.Mean)-mean) / math.Max(math.Abs(mean), 1e-30); d > 1e-6 {
		t.Errorf("Mean = %v, want %v (relative %g)", m.Mean, mean, d)
	}
	if m.Variance < 0 || math.Abs(float64(m.Variance)-variance) > 1e-3*variance+1e-9 {
		t.Errorf("Variance = %v, want %v", m.Variance, variance)
	}
}

func realSamples(c measureCase) ([]float32, []float64) {
	r := rand.New(rand.NewSource(8))
	f32 := make([]float32, c.n)
	f64 := make([]float64, c.n)
	for i := range f32 {
		f32[i] = float32(c.off + c.sd*r.NormFloat64())
		f64[i] = float64(f32[i])
	}
	return f32, f64
}

// TestMeasure1D_Precision: variance is the mean squared deviation; with a large offset the shortcut mean(x^2) - mean(x)^2
// in float32 gave negative values and values a million times too large.
func TestMeasure1D_Precision(t *testing.T) {
	defer deadline(t)()
	for _, c := range measureCases {
		t.Run(fmt.Sprintf("n=%d/off=%g/sd=%g", c.n, c.off, c.sd), func(t *testing.T) {
			x32, x64 := realSamples(c)
			checkMeasure(t, Measure1D(vec.Vector(x32)), x64)
		})
	}
}

func TestMeasure2D_Precision(t *testing.T) {
	defer deadline(t)()
	for _, c := range measureCases {
		if c.n%2 != 0 {
			continue
		}
		t.Run(fmt.Sprintf("n=%d/off=%g/sd=%g", c.n, c.off, c.sd), func(t *testing.T) {
			x32, x64 := realSamples(c)
			checkMeasure(t, Measure2D(mat.New(2, c.n/2, x32...)), x64)
		})
	}
}

// For complex signals the measurements are those of the magnitudes |z| (RMS of |z|, mean and variance of |z|).
func complexMagnitudes(c measureCase) (types.Tensor, []float64) {
	r := rand.New(rand.NewSource(9))
	z := make([]complex64, c.n)
	mag := make([]float64, c.n)
	for i := range z {
		re := float32(c.off + c.sd*r.NormFloat64())
		im := float32(c.sd * r.NormFloat64())
		z[i] = complex(re, im)
		mag[i] = math.Hypot(float64(re), float64(im))
	}
	t := tensor.New(types.C64, shape.NewShape(c.n))
	copy(types.GetTensorData[[]complex64](t), z)
	return t, mag
}

func TestMeasure1DC_Precision(t *testing.T) {
	defer deadline(t)()
	for _, c := range measureCases {
		t.Run(fmt.Sprintf("n=%d/off=%g/sd=%g", c.n, c.off, c.sd), func(t *testing.T) {
			z, mag := complexMagnitudes(c)
			checkMeasure(t, Measure1DC(z), mag)
		})
	}
}

func TestMeasure2DC_Precision(t *testing.T) {
	defer deadline(t)()
	for _, c := range measureCases {
		if c.n%2 != 0 {
			continue
		}
		t.Run(fmt.Sprintf("n=%d/off=%g/sd=%g", c.n, c.off, c.sd), func(t *testing.T) {
			z1, mag := complexMagnitudes(c)
			z := tensor.New(types.C64, shape.NewShape(2, c.n/2))
			copy(types.GetTensorData[[]complex64](z), types.GetTensorData[[]complex64](z1))
			checkMeasure(t, Measure2DC(z), mag)
		})
	}
}
