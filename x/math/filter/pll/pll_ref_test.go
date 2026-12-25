package pll

import (
	"math"
	"testing"
)

// Reference: the SPEC's PI loop in float64, the gains from the documented bandwidth and damping (Kp = 2*zeta*wn, Ki = wn^2,
// wn = 2*pi*B/symbolRate: the normalised second-order loop of Best, "Phase-Locked Loops", or Gardner's
// "Phase-lock techniques" ch. 2), the error a phase in radians that only matters modulo 2*pi:
//
//	w += Ki*e;  theta += Kp*e + w
func TestLoopFollowsTheSpecEquations(t *testing.T) {
	const rate, bw, zeta = 1000.0, 50.0, 0.707
	loop := NewFromLoopBandwidth(bw, rate, zeta)
	wn := 2 * math.Pi * bw / rate
	kp, ki := 2*zeta*wn, wn*wn
	var theta, w float64
	for n := 0; n < 200; n++ {
		e := 0.8*math.Sin(float64(n)/17) - 0.1 // always inside (-pi, pi)
		w += ki * e
		theta = wrap(theta + kp*e + w)
		loop.Update(float32(e))
		if got := float64(loop.Phase()); math.Abs(got-theta) > 1e-4 {
			t.Fatalf("step %d: phase %v, reference %v", n, got, theta)
		}
		if got := float64(loop.FrequencyOffset()) * 2 * math.Pi / rate; math.Abs(got-w) > 1e-5 {
			t.Fatalf("step %d: frequency %v rad/symbol, reference %v", n, got, w)
		}
	}
}

func wrap(x float64) float64 { return math.Remainder(x, 2*math.Pi) }

// A phase error is an angle: e and e + 2*pi*k are the same error, however large k, for a caller who hands over an
// unwrapped phase difference (the loop's own phase is wrapped, the signal's is not).
func TestUpdateTakesTheErrorModuloTwoPi(t *testing.T) {
	for _, k := range []int{-20, -3, -1, 1, 2, 10, 20} {
		a := NewFromLoopBandwidth(50, 1000, 0.707)
		b := NewFromLoopBandwidth(50, 1000, 0.707)
		for n := 0; n < 30; n++ {
			e := 0.6 * math.Sin(float64(n)/5)
			a.Update(float32(e))
			b.Update(float32(e + 2*math.Pi*float64(k)))
			if d := math.Abs(float64(a.Phase() - b.Phase())); d > 2e-3 && math.Abs(d-2*math.Pi) > 2e-3 {
				t.Fatalf("k=%d step %d: phase %v for the wrapped error, %v for the error + 2*pi*k", k, n, a.Phase(), b.Phase())
			}
			if d := math.Abs(float64(a.FrequencyOffset() - b.FrequencyOffset())); d > 0.05 {
				t.Fatalf("k=%d step %d: frequency %v Hz vs %v Hz", k, n, a.FrequencyOffset(), b.FrequencyOffset())
			}
		}
	}
}

// Rotate turns a sample by the negative loop phase: after one update of New(kp, ki) with error e the phase is
// (kp+ki)*e, and (1, 0) comes out as (cos phase, -sin phase).
func TestRotateByTheNegativePhase(t *testing.T) {
	const kp, ki, e = 0.1, 0.01, math.Pi / 2
	loop := New(kp, ki, 1000)
	loop.Update(e)
	phase := (kp + ki) * e
	i, q := loop.Rotate(1, 0)
	if math.Abs(float64(i)-math.Cos(phase)) > 1e-5 || math.Abs(float64(q)+math.Sin(phase)) > 1e-5 {
		t.Fatalf("Rotate(1,0) = (%v, %v), want (%v, %v)", i, q, math.Cos(phase), -math.Sin(phase))
	}
}
