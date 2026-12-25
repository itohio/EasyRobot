package calib

import (
	"errors"
	"testing"
)

func noisyFaces(seed lcg) []Pose {
	r := seeded(seed)
	sen := poseSensor{offset: [3]float64{0.31, -0.22, 0.47}, scale: [3]float64{1.02, 0.97, 1.035}, noise: 0.015, n: 300, r: r}
	var poses []Pose
	for i, f := range sixFaces(r) {
		poses = append(poses, sen.pose(f, [3]float32{0.01 * float32(i), -0.02, 0.5}))
	}
	return poses
}

func eightPoses() []Pose {
	r := seeded(7001)
	sen := poseSensor{offset: [3]float64{0.1, 0.2, 0.3}, scale: [3]float64{1.01, 0.99, 1}, noise: 0.015, n: 300, r: r}
	var poses []Pose
	for _, f := range sixFaces(r) {
		poses = append(poses, sen.pose(f, [3]float32{0.1, 0.2, 0.3}))
	}
	for range 2 {
		poses = append(poses, sen.pose(onSphere(r), [3]float32{0.3, 0.2, 0.1}))
	}
	return poses
}

// The fits SolveModel gives for fixed poses (values from the code before it was split, to 1e-5, which is float32
// rounding): model, offset, scale, gyro bias, residuals, RMS and condition.
func TestSolveModelCharacterisation(t *testing.T) {
	type want struct {
		offset, scale, gyro [3]float64
		residual            []float64
		rms, cond           float64
	}
	for _, c := range []struct {
		name  string
		poses []Pose
		model Model
		want  want
	}{
		{"six faces, offset and scale", noisyFaces(1002), OffsetScale, want{
			[3]float64{0.30966887, -0.21943812, 0.46938118}, [3]float64{1.0199366, 0.9699672, 1.0349001}, [3]float64{0.025, -0.02, 0.5},
			[]float64{0, 0, 0, 0, 0, 0}, 0, 1.1240951}},
		{"six faces, offset only", noisyFaces(1002), OffsetOnly, want{
			[3]float64{0.3064747, -0.2006693, 0.46917987}, [3]float64{1, 1, 1}, [3]float64{0.025, -0.02, 0.5},
			[]float64{0.19737372, 0.19063334, -0.31163937, -0.2744232, 0.3417546, 0.3396427}, 0.28280678, 1.0177513}},
		{"four faces, offset only", noisyFaces(1002)[:4], OffsetOnly, want{
			[3]float64{0.29100397, -0.21013613, -0.21670087}, [3]float64{1, 1, 1}, [3]float64{0.015, -0.02, 0.5},
			[]float64{0.25259808, 0.2296884, -0.25924557, -0.23959205}, 0.24554795, 7.0097647}},
		{"eight poses, offset and scale", eightPoses(), OffsetScale, want{
			[3]float64{0.09966647, 0.20001927, 0.29987335}, [3]float64{1.0099525, 0.9900423, 0.9999443}, [3]float64{0.15, 0.2, 0.25},
			[]float64{-1.918126e-05, -0.00047276082, -1.3572102e-05, -0.00018374255, -0.0001182125, 5.988379e-05, 0.0005334631, 0.00021406061},
			0.0002751775, 1.4709518}},
	} {
		t.Run(c.name, func(t *testing.T) {
			fit, err := solverWith(t, c.poses...).SolveModel(c.model)
			if err != nil {
				t.Fatal(err)
			}
			if fit.Model != c.model || fit.Poses != len(c.poses) {
				t.Errorf("model %v from %d poses", fit.Model, fit.Poses)
			}
			for i := range 3 {
				for _, v := range []struct {
					what      string
					got, want float64
				}{
					{"offset", float64(fit.Offset[i]), c.want.offset[i]},
					{"scale", float64(fit.Scale[i]), c.want.scale[i]},
					{"gyro bias", float64(fit.GyroBias[i]), c.want.gyro[i]},
				} {
					if !near(float32(v.got), v.want, 1e-5) {
						t.Errorf("%s[%d] = %v, want %v", v.what, i, v.got, v.want)
					}
				}
			}
			for p := range MaxPoses {
				want := 0.0
				if p < len(c.want.residual) {
					want = c.want.residual[p]
				}
				if !near(fit.Residual[p], want, 1e-5) {
					t.Errorf("residual[%d] = %v, want %v", p, fit.Residual[p], want)
				}
			}
			if !near(fit.RMS, c.want.rms, 1e-5) || !near(fit.Cond, c.want.cond, 1e-5) {
				t.Errorf("RMS %v cond %v, want %v %v", fit.RMS, fit.Cond, c.want.rms, c.want.cond)
			}
		})
	}
}

// How many poses each model needs, and what a short count returns.
func TestSolveModelNeedsThreeOrSixPoses(t *testing.T) {
	for _, c := range []struct {
		n     int
		model Model
		want  error
	}{
		{2, OffsetOnly, ErrTooFew}, {3, OffsetOnly, ErrIllPosed}, {4, OffsetOnly, nil}, {5, OffsetOnly, nil},
		{2, OffsetScale, ErrTooFew}, {5, OffsetScale, ErrTooFew}, {6, OffsetScale, nil},
	} {
		_, err := solverWith(t, noisyFaces(1002)[:c.n]...).SolveModel(c.model)
		if !errors.Is(err, c.want) {
			t.Errorf("%d poses, %v: %v, want %v", c.n, c.model, err, c.want)
		}
	}
}
