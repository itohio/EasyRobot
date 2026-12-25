package kalman

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Two readings of the same state with no noise make the innovation covariance S = H P H' + R singular: no gain exists. The update
// used S^-1 = I then, which doubled the correction (x1 = 2 for a state that both readings said was 1) and left a negative
// variance (P11 = -1). A singular innovation now skips the update: the state and covariance stay the prediction's.
func singularFilter() *Kalman {
	F := mat.Matrix{{1, 0.1}, {0, 1}}
	H := mat.Matrix{{1, 0}, {1, 0}}
	Q := mat.Matrix{{0.01, 0}, {0, 0.01}}
	R := mat.Matrix{{0, 0}, {0, 0}}
	kf := New(2, 2, F, H, Q, R)
	kf.SetState(vec.NewFrom(0.3, 0.2))
	return kf
}

func TestSingularInnovationSkipsTheUpdate(t *testing.T) {
	defer deadline(t)()
	for name, run := range map[string]func(kf *Kalman){
		"UpdateMeasurement": func(kf *Kalman) { kf.Predict().UpdateMeasurement(vec.NewFrom(1, 1)) },
		"Update":            func(kf *Kalman) { kf.Update(0.1, vec.NewFrom(1, 1)) },
	} {
		t.Run(name, func(t *testing.T) {
			want := singularFilter()
			want.Predict() // predict only

			got := singularFilter()
			run(got)
			for i := range want.Output() {
				if v := got.Output()[i]; math.IsNaN(float64(v)) || v != want.Output()[i] {
					t.Errorf("state %v, predict-only gives %v", got.Output(), want.Output())
					break
				}
			}
			for i := range want.P {
				for j := range want.P[i] {
					v := got.P[i][j]
					if math.IsNaN(float64(v)) || v != want.P[i][j] || (i == j && v < 0) {
						t.Errorf("covariance %v, predict-only gives %v", got.P, want.P)
						return
					}
				}
			}
		})
	}
}

// A filter whose innovation is not singular is not affected: the same filter with a measurement noise takes the update.
func TestNonSingularInnovationStillUpdates(t *testing.T) {
	defer deadline(t)()
	kf := singularFilter()
	kf.R = mat.Matrix{{0.1, 0}, {0, 0.1}}
	predicted := singularFilter()
	predicted.Predict()
	kf.Predict().UpdateMeasurement(vec.NewFrom(1, 1))
	if kf.Output()[0] == predicted.Output()[0] || kf.P[0][0] >= predicted.P[0][0] {
		t.Fatalf("state %v P %v: the update did not happen (prediction %v, %v)", kf.Output(), kf.P, predicted.Output(), predicted.P)
	}
}
