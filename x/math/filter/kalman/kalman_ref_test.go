package kalman

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Reference: the textbook linear Kalman filter (Kalman 1960; Welch & Bishop, "An Introduction to the Kalman Filter",
// eqs. 1.9-1.12 and 1.11-1.13): predict x- = Fx, P- = FPF' + Q; update K = P-H'(HP-H' + R)^-1, x = x- + K(z - Hx-),
// P = (I - KH)P-; written by hand in float64 for a scalar and for a 2-state constant-velocity model.

// A scalar random-walk filter (F = H = 1) follows the float64 reference step by step, and its gain settles at the closed
// form of the steady state: P-^2 - Q*P- - Q*R = 0, K = P-/(P- + R).
func TestScalarFilterMatchesReferenceAndSteadyStateGain(t *testing.T) {
	const q, r = 0.01, 0.5
	kf := New(1, 1, mat.Matrix{{1}}, mat.Matrix{{1}}, mat.Matrix{{q}}, mat.Matrix{{r}})
	x, p := 0.0, 1.0 // the documented start: zero state, identity covariance
	var gain float64
	for i := 0; i < 300; i++ {
		z := 1 + 0.1*math.Sin(float64(i))
		p += q
		gain = p / (p + r)
		x += gain * (z - x)
		p *= 1 - gain

		kf.Predict()
		kf.UpdateMeasurement(vec.NewFrom(float32(z)))
		if got := float64(kf.Output()[0]); math.Abs(got-x) > 1e-4 {
			t.Fatalf("step %d: state %v, reference %v", i, got, x)
		}
		if got := float64(kf.P[0][0]); math.Abs(got-p) > 1e-4 {
			t.Fatalf("step %d: covariance %v, reference %v", i, got, p)
		}
	}
	pp := (q + math.Sqrt(q*q+4*q*r)) / 2
	want := pp / (pp + r)
	if got := float64(kf.K[0][0]); math.Abs(got-want) > 1e-4 || math.Abs(gain-want) > 1e-6 {
		t.Fatalf("steady gain %v, closed form %v (reference run %v)", got, want, gain)
	}
}

// A constant-velocity model (state position, velocity; position measured) follows the float64 reference through
// Predict and UpdateMeasurement for 100 steps, state and covariance.
func TestConstantVelocityFilterMatchesReference(t *testing.T) {
	const dt, q, r = 0.1, 0.05, 0.4
	F := mat.Matrix{{1, dt}, {0, 1}}
	H := mat.Matrix{{1, 0}}
	Q := mat.Matrix{{q, 0}, {0, q}}
	R := mat.Matrix{{r}}
	kf := New(2, 1, F, H, Q, R)

	x := [2]float64{}
	P := [2][2]float64{{1, 0}, {0, 1}}
	for i := 0; i < 100; i++ {
		z := 2*dt*float64(i) + 0.3*math.Cos(float64(3*i))
		// predict
		x = [2]float64{x[0] + dt*x[1], x[1]}
		var FP, Pn [2][2]float64
		f := [2][2]float64{{1, dt}, {0, 1}}
		for a := 0; a < 2; a++ {
			for b := 0; b < 2; b++ {
				for c := 0; c < 2; c++ {
					FP[a][b] += f[a][c] * P[c][b]
				}
			}
		}
		for a := 0; a < 2; a++ {
			for b := 0; b < 2; b++ {
				for c := 0; c < 2; c++ {
					Pn[a][b] += FP[a][c] * f[b][c]
				}
			}
		}
		Pn[0][0] += q
		Pn[1][1] += q
		P = Pn
		// update, H = [1 0]
		s := P[0][0] + r
		k := [2]float64{P[0][0] / s, P[1][0] / s}
		y := z - x[0]
		x[0] += k[0] * y
		x[1] += k[1] * y
		P = [2][2]float64{
			{(1 - k[0]) * P[0][0], (1 - k[0]) * P[0][1]},
			{P[1][0] - k[1]*P[0][0], P[1][1] - k[1]*P[0][1]},
		}

		kf.Predict()
		kf.UpdateMeasurement(vec.NewFrom(float32(z)))
		for a := 0; a < 2; a++ {
			if got := float64(kf.Output()[a]); math.Abs(got-x[a]) > 2e-3 {
				t.Fatalf("step %d: state[%d] %v, reference %v", i, a, got, x[a])
			}
			for b := 0; b < 2; b++ {
				if got := float64(kf.P[a][b]); math.Abs(got-P[a][b]) > 2e-3 {
					t.Fatalf("step %d: P[%d][%d] %v, reference %v", i, a, b, got, P[a][b])
				}
			}
		}
	}
}
