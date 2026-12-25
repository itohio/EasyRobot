package kalman

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Update is Predict and UpdateMeasurement with the given measurement: a reading of exactly zero is a reading, and pulls
// the state to zero as any other value pulls it to its own. Update used to skip an all-zero measurement as if none had
// been given.
func TestUpdateTakesAZeroMeasurement(t *testing.T) {
	defer deadline(t)()
	mk := func() *Kalman {
		kf := New(1, 1, mat.Matrix{{1}}, mat.Matrix{{1}}, mat.Matrix{{0.01}}, mat.Matrix{{0.5}})
		kf.SetState(vec.NewFrom(2))
		return kf
	}
	want := mk()
	want.Predict().UpdateMeasurement(vec.NewFrom(0))
	if want.Output()[0] >= 2 {
		t.Fatalf("setup: the reference update did not move the state (%v)", want.Output()[0])
	}

	got := mk()
	got.Update(1, vec.NewFrom(0))
	if got.Output()[0] != want.Output()[0] || got.P[0][0] != want.P[0][0] {
		t.Fatalf("Update with measurement 0: state %v P %v, Predict+UpdateMeasurement gives %v, %v",
			got.Output()[0], got.P[0][0], want.Output()[0], want.P[0][0])
	}
}

// A nil measurement is no measurement: the filter predicts and keeps the state's uncertainty growing.
func TestUpdateWithNoMeasurementOnlyPredicts(t *testing.T) {
	defer deadline(t)()
	kf := New(1, 1, mat.Matrix{{1}}, mat.Matrix{{1}}, mat.Matrix{{0.01}}, mat.Matrix{{0.5}})
	kf.SetState(vec.NewFrom(2))
	kf.Update(1, nil)
	if kf.Output()[0] != 2 || kf.P[0][0] != 1.01 {
		t.Fatalf("state %v P %v after a prediction with no measurement, want 2 and 1.01", kf.Output()[0], kf.P[0][0])
	}
}
