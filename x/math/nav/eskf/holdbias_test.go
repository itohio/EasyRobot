package eskf

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/nav/calib"
)

// biasStream feeds a steady hand's stream into f: 10 s held, a 30° tilt about x in 1 s, 10 s held, 5 s of
// shaking with the accelerometer clipping, 10 s held. after runs after every sample.
func biasStream(h *hand, f *Filter, after func()) {
	hold := func(q quat, s float64) {
		for range int(s * rate) {
			a, g, _ := h.sample(q, [3]float64{}, [3]float64{})
			f.Update(1/rate, a, g)
			after()
		}
	}
	hold(upright, 10)
	for i := 1; i <= int(rate); i++ {
		ang, w := quintic(float64(i)/rate, 30*math.Pi/180, 1)
		a, g, _ := h.sample(upright.mul(axisAngle([3]float64{1, 0, 0}, ang)), [3]float64{}, [3]float64{w, 0, 0})
		f.Update(1/rate, a, g)
		after()
	}
	tilted := upright.mul(axisAngle([3]float64{1, 0, 0}, 30*math.Pi/180))
	hold(tilted, 10)
	q := shake(h, func(a, g [3]float32) { f.Update(1/rate, a, g); after() }, tilted, 5, 9, nil)
	hold(q, 10)
}

// offByAFew is a calibration whose gyro bias is off the hand's by 10, −8 and 6 mrad/s: a prior that is wrong,
// to see what the tilt update does to it. It returns the bias it was given.
func offByAFew(h *hand, f *Filter) [3]float32 {
	h.off = [3]float64{}
	d := [3]float64{0.010, -0.008, 0.006}
	var gb [3]float32
	for i := range 3 {
		gb[i] = float32(h.gb[i] + d[i])
	}
	f.Prior(&calib.Fit{GyroBias: gb, RMS: 0.01, Scale: [3]float32{1, 1, 1}}, 0)
	return gb
}

func filterWith(t *testing.T, hold bool) Filter {
	t.Helper()
	c := DefaultConfig()
	c.HoldGyroBias = hold
	f, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	return f
}

// With HoldGyroBias the tilt update leaves the gyro's bias at the calibration's, bit for bit after every sample
// of a rest, a tilt and a shake with the accelerometer clipping, though the calibration is off by up to 10 mrad/s
// and the attitude drifts against it. Its variance is never below the prior's (4e-6 rad²/s²: only the random walk
// adds to it), and the covariance stays a covariance.
func TestHeldGyroBiasStaysThePriors(t *testing.T) {
	for seed := uint64(21); seed <= 23; seed++ {
		h := steadyHand(seed)
		f := filterWith(t, true)
		prior := offByAFew(h, &f)
		moved, small, samples := 0, 0, 0
		worst := math.Inf(1)
		biasStream(h, &f, func() {
			if samples++; !f.ready {
				return
			}
			if f.GyroBias != prior {
				moved++
			}
			for i := range 3 {
				if f.cov.p[iBg+i][iBg+i] < 4e-6 {
					small++
				}
			}
			if samples%100 == 0 {
				worst = min(worst, minEigCorr(&f))
			}
		})
		if moved != 0 {
			t.Errorf("seed %d: the gyro bias was not the calibration's %v after %d of %d samples", seed, prior, moved, samples)
		}
		if small != 0 {
			t.Errorf("seed %d: a gyro bias variance fell below the prior's 4e-6 %d times", seed, small)
		}
		if worst < -1e-3 {
			t.Errorf("seed %d: smallest eigenvalue of the correlation matrix %.4f (want ≥ −0.001)", seed, worst)
		}
	}
}

// Without it (the zero value) the same stream teaches the gyro's bias: from a prior off by 10 mrad/s on x the
// estimate ends within 5 (measured 0.7–1.2 on three seeds), so the held test above is not passing for want of
// anything to hold.
func TestGyroBiasIsLearnedByDefault(t *testing.T) {
	for seed := uint64(21); seed <= 23; seed++ {
		h := steadyHand(seed)
		f := filterWith(t, false)
		prior := offByAFew(h, &f)
		biasStream(h, &f, func() {})
		if f.GyroBias == prior {
			t.Fatalf("seed %d: the gyro bias is still the calibration's", seed)
		}
		if e := math.Abs(float64(f.GyroBias[0]) - h.gb[0]); e > 0.005 {
			t.Errorf("seed %d: the gyro bias is %.4f rad/s off on x (the prior's was 0.010; want ≤ 0.005)", seed, e)
		}
	}
}

// With HoldGyroBias and a right calibration the filter is as good a tilt estimator as without: 20 s after
// 10 s of shaking (clipping) the attitude is within 0.5° of the true one (measured 0.01–0.02°), as
// TestTiltRecoversAfterShaking has it, and the gyro bias is still the calibration's bit for bit.
func TestHeldGyroBiasWithARightPriorTracksTheTilt(t *testing.T) {
	for seed := uint64(1); seed <= 3; seed++ {
		h := steadyHand(seed)
		f := filterWith(t, true)
		calibrated(h, &f)
		prior := f.GyroBias
		hold(h, &f, upright, 5)
		shake(h, func(a, g [3]float32) { f.Update(1/rate, a, g) }, upright, 10, seed, nil)
		desk := newHand(seed+100, 0, 0)
		desk.off, desk.gb = h.off, h.gb
		var qt quat
		for range int(20 * rate) {
			var a, g [3]float32
			a, g, qt = desk.sample(upright, [3]float64{}, [3]float64{})
			f.Update(1/rate, a, g)
		}
		if e := tiltErr(&f, qt); e > 0.5 {
			t.Errorf("seed %d: tilt %.2f° off 20 s after the put-down (want ≤ 0.5°)", seed, e)
		}
		if f.GyroBias != prior {
			t.Errorf("seed %d: the gyro bias %v is not the calibration's %v", seed, f.GyroBias, prior)
		}
	}
}
