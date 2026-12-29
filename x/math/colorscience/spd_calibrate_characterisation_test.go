package colorscience

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// calibrateCases pin SPD.Calibrate: unsorted and fractional-index pairs,
// linear extrapolation before the first and after the last point, the
// Catmull-Rom segments with clamped end controls, and the no-extrapolation
// case. Wavelengths are compared with a tolerance (fused multiply-add differs
// between arm64 and amd64).
var calibrateCases = []struct {
	name  string
	n     int
	pairs []float32
	want  []float32
}{
	{"interior points, unsorted, both extrapolations", 12, []float32{9, 650, 2, 450, 5, 560},
		[]float32{376.66666, 413.33334, 450, 479.25925, 520.7407, 560, 586.0156, 611.875, 634.2969, 650, 672.5, 695}},
	{"two interior points", 8, []float32{5, 400, 2, 100},
		[]float32{-100, 0, 100, 188.88889, 311.1111, 400, 500, 600}},
	{"points on both ends, four segments", 10, []float32{0, 400, 3, 430, 6, 520, 9, 700},
		[]float32{400, 405.55554, 414.44446, 430, 452.22223, 481.1111, 520, 580, 650, 700}},
	{"fractional indices truncate", 6, []float32{4.9, 40, 1.2, 10},
		[]float32{0, 10, 18.88889, 31.111113, 40, 50}},
	{"adjacent points", 5, []float32{1, 10, 2, 30, 3, 40},
		[]float32{-10, 10, 30, 40, 50}},
}

func TestCalibrateCharacterisation(t *testing.T) {
	for _, tc := range calibrateCases {
		t.Run(tc.name, func(t *testing.T) {
			wl, vals := vec.New(tc.n), vec.New(tc.n)
			for i := range vals {
				wl[i] = -1
				vals[i] = float32(i*i + 1)
			}
			spd := mustSPD(wl, vals)
			got, err := spd.Calibrate(tc.pairs...)
			if err != nil {
				t.Fatal(err)
			}
			if got.Len() != tc.n {
				t.Fatalf("Len = %d, want %d", got.Len(), tc.n)
			}
			for i := 0; i < tc.n; i++ {
				if d := got.Wavelengths()[i] - tc.want[i]; d > 1e-3 || d < -1e-3 {
					t.Errorf("wavelength[%d] = %v, want %v", i, got.Wavelengths()[i], tc.want[i])
				}
				if got.Values()[i] != float32(i*i+1) {
					t.Errorf("value[%d] = %v, want %v", i, got.Values()[i], i*i+1)
				}
				if spd.Wavelengths()[i] != -1 {
					t.Errorf("receiver wavelength[%d] changed to %v", i, spd.Wavelengths()[i])
				}
			}
		})
	}
}

func TestCalibrateErrorsCharacterisation(t *testing.T) {
	five := mustSPD(vec.New(5), vec.New(5))
	cases := []struct {
		name  string
		spd   SPD
		pairs []float32
		want  string
	}{
		{"nil matrix", SPD{}, []float32{0, 1, 1, 2}, "SPD matrix cannot be nil"},
		{"no pairs", five, nil, "pairs cannot be empty"},
		{"odd pairs", five, []float32{0, 1, 2}, "pairs length must be even (index, wavelength pairs), got 3"},
		{"empty SPD", mustSPD(vec.New(0), vec.New(0)), []float32{0, 1, 1, 2}, "SPD cannot be empty"},
		{"index too large", five, []float32{0, 1, 5, 2}, "calibration point index 5 out of range [0, 5)"},
		{"index negative", five, []float32{-1, 1, 2, 2}, "calibration point index -1 out of range [0, 5)"},
		{"range error before count error", five, []float32{7, 1}, "calibration point index 7 out of range [0, 5)"},
		{"one point", five, []float32{2, 1}, "at least 2 calibration points required, got 1"},
		{"duplicate index", five, []float32{3, 1, 0, 2, 3, 9}, "duplicate calibration point at index 3"},
		{"duplicate after truncation", five, []float32{1.2, 1, 1.9, 2}, "duplicate calibration point at index 1"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := tc.spd.Calibrate(tc.pairs...)
			if err == nil || err.Error() != tc.want {
				t.Fatalf("error = %v, want %q", err, tc.want)
			}
			if got.Matrix != nil {
				t.Errorf("SPD returned with an error: %+v", got)
			}
		})
	}
}
