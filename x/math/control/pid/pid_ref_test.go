package pid

import (
	"math"
	"testing"

	"github.com/itohio/EasyRobot/x/math/vec"
)

// Reference: the discrete PID as documented, in float64 by hand (derivative on the measurement, integral clamped as it
// accumulates, output clamped), for a scripted trajectory of input, target and sample period that saturates both the
// integral and the output:
//
//	e = target - input
//	i = clamp(i + Ki*e*dt, min, max)
//	u = clamp(Kp*e + i - Kd*(input - lastInput)/dt, min, max)
type refPID struct{ kp, ki, kd, lo, hi, i, last float64 }

func (r *refPID) step(input, target, dt float64) float64 {
	clamp := func(v float64) float64 { return math.Min(math.Max(v, r.lo), r.hi) }
	e := target - input
	r.i = clamp(r.i + r.ki*e*dt)
	u := clamp(r.kp*e + r.i - r.kd*(input-r.last)/dt)
	r.last = input
	return u
}

func script(n int) (in, tgt, dt float64) {
	return 3*math.Sin(float64(n)*0.07) + 0.01*float64(n), 5 * math.Copysign(1, math.Sin(float64(n)*0.031)), 0.005 + 0.01*float64(n%5)
}

// PID1D follows the reference over 400 steps with saturation of both the integral and the output.
func TestPID1DMatchesReference(t *testing.T) {
	c := New1D(1.7, 3.1, 0.04, -4, 4)
	r := &refPID{1.7, 3.1, 0.04, -4, 4, 0, 0}
	var saturatedI, saturatedU bool
	for n := 0; n < 400; n++ {
		in, tgt, dt := script(n)
		c.Input, c.Target = float32(in), float32(tgt)
		c.Update(float32(dt))
		want := r.step(float64(float32(in)), float64(float32(tgt)), float64(float32(dt)))
		saturatedI = saturatedI || math.Abs(r.i) == 4
		saturatedU = saturatedU || math.Abs(want) == 4
		if math.Abs(float64(c.Output)-want) > 2e-3 {
			t.Fatalf("step %d: output %v, reference %v", n, c.Output, want)
		}
	}
	if !saturatedI || !saturatedU {
		t.Fatalf("the script does not saturate the integral (%v) and the output (%v)", saturatedI, saturatedU)
	}
}

// The vector PID gives, per channel, what the scalar one gives for that channel's gains and limits (to float32 rounding).
func TestPIDChannelsMatchPID1D(t *testing.T) {
	p, i, d := vec.NewFrom(1.7, 0.4, 2), vec.NewFrom(3.1, 0, 0.5), vec.NewFrom(0.04, 0.2, 0)
	lo, hi := vec.NewFrom(-4, -1, -10), vec.NewFrom(4, 1, 10)
	c := New(p, i, d, lo, hi)
	var s [3]PID1D
	for k := range s {
		s[k] = New1D(p[k], i[k], d[k], lo[k], hi[k])
	}
	for n := 0; n < 300; n++ {
		in, tgt, dt := script(n)
		for k := range s {
			c.Input[k], c.Target[k] = float32(in)*float32(k+1), float32(tgt)/float32(k+1)
			s[k].Input, s[k].Target = c.Input[k], c.Target[k]
			s[k].Update(float32(dt))
		}
		c.Update(float32(dt))
		for k := range s {
			if math.Abs(float64(c.Output[k]-s[k].Output)) > 1e-5 { // the two evaluate the terms in a different order: a few ulps apart
				t.Fatalf("step %d channel %d: vector %v, scalar %v", n, k, c.Output[k], s[k].Output)
			}
		}
	}
}

// Reset drops the integral and the remembered input: the first Update after it has no derivative kick and no integral
// history, equal to a fresh controller started at that input.
func TestPIDResetEqualsFreshStartAtTheInput(t *testing.T) {
	used := New1D(2, 5, 0.3, -9, 9)
	for n := 0; n < 50; n++ {
		in, tgt, dt := script(n)
		used.Input, used.Target = float32(in), float32(tgt)
		used.Update(float32(dt))
	}
	used.Input, used.Target = 1.5, 2
	used.Reset()
	used.Update(0.01)

	fresh := New1D(2, 5, 0.3, -9, 9)
	fresh.Input, fresh.Target = 1.5, 2
	fresh.Reset()
	fresh.Update(0.01)
	if used.Output != fresh.Output {
		t.Fatalf("after Reset the output is %v, a fresh controller gives %v", used.Output, fresh.Output)
	}
	// and it is what the formula says: e = 0.5, i = 5*0.5*0.01, no derivative
	if want := 2*0.5 + 5*0.5*0.01; math.Abs(float64(used.Output)-want) > 1e-6 {
		t.Fatalf("output %v, formula %v", used.Output, want)
	}
}
