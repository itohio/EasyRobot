package ekalman

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/mat"
	"github.com/itohio/EasyRobot/x/math/vec"
)

// Reference: the extended Kalman filter of Welch & Bishop, "An Introduction to the Kalman Filter", section 2.2
// (eqs. 2.14-2.17 time update, 2.18-2.20 measurement update): x- = f(x), P- = A P A' + Q with A = df/dx taken at the
// previous estimate x; K = P- H'(H P- H' + R)^-1 with H = dh/dx at x-; x = x- + K(z - h(x-)); P = (I - KH)P-.
// The model: logistic growth f(x) = x + dt*x*(1-x) measured through h(x) = x*x, in float64 by hand.

const (
	refDt = 0.2
	refQ  = 0.001
	refR  = 0.05
)

func refModel() (f StateTransitionFunc, h MeasurementFunc) {
	f = func(x, _ vec.Vector, dt float32) vec.Vector {
		return vec.NewFrom(x[0] + dt*x[0]*(1-x[0]))
	}
	h = func(x vec.Vector) vec.Vector { return vec.NewFrom(x[0] * x[0]) }
	return f, h
}

func runReference(t *testing.T, ekf *EKF, tol float64) {
	t.Helper()
	x, p := 0.3, 0.5
	ekf.SetState(vec.NewFrom(float32(x))).SetCovariance(mat.Matrix{{float32(p)}})
	for i := 0; i < 60; i++ {
		truth := 0.3 + 0.5*(1-math.Exp(-0.1*float64(i)))
		z := truth*truth + 0.02*math.Sin(float64(5*i))

		a := 1 + refDt*(1-2*x) // df/dx at the previous estimate
		x = x + refDt*x*(1-x)
		p = a*p*a + refQ
		hh := 2 * x // dh/dx at the predicted state
		k := p * hh / (hh*p*hh + refR)
		x += k * (z - x*x)
		p *= 1 - k*hh

		ekf.Predict(refDt)
		ekf.UpdateMeasurement(vec.NewFrom(float32(z)))
		if got := float64(ekf.Output()[0]); math.Abs(got-x) > tol {
			t.Fatalf("step %d: state %v, reference %v", i, got, x)
		}
		if got := float64(ekf.P[0][0]); math.Abs(got-p) > tol {
			t.Fatalf("step %d: covariance %v, reference %v", i, got, p)
		}
	}
}

// With analytic Jacobians the filter follows the float64 reference through 60 steps, state and covariance.
func TestEKFAnalyticJacobiansMatchReference(t *testing.T) {
	f, h := refModel()
	fj := func(x, _ vec.Vector, dt float32) mat.Matrix { return mat.Matrix{{1 + dt*(1-2*x[0])}} }
	hj := func(x vec.Vector) mat.Matrix { return mat.Matrix{{2 * x[0]}} }
	runReference(t, New(1, 1, f, h, fj, hj, mat.Matrix{{refQ}}, mat.Matrix{{refR}}), 1e-4)
}

// With numerical Jacobians it matches within the float32 step error of the central differences.
func TestEKFNumericalJacobiansMatchReference(t *testing.T) {
	f, h := refModel()
	runReference(t, New(1, 1, f, h, nil, nil, mat.Matrix{{refQ}}, mat.Matrix{{refR}}), 5e-3)
}
