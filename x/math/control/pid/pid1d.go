package pid

import (
	"github.com/itohio/EasyRobot/x/math"
)

// PID1D is a scalar PID controller with output clamping. Input and Target are set by the caller before Update; Output is written by Update. The derivative acts on the input change, not on the error.
type PID1D struct {
	P, I, D               float32
	min, max              float32
	Input, Output, Target float32
	lastInput, iTerm      float32
}

// New1D returns a PID1D with gains p, i, d and min, max as the limits for both the integral term and the output; Input, Output and Target start at 0.
func New1D(p, i, d, min, max float32) PID1D {
	return PID1D{
		P:   p,
		I:   i,
		D:   d,
		min: min,
		max: max,
	}
}

// Reset sets the stored previous input to the current Input and zeroes the integral term; Output is left unchanged. It returns p.
func (p *PID1D) Reset() *PID1D {
	p.lastInput = p.Input
	p.iTerm = 0
	return p
}

// Update advances the controller by samplePeriod (seconds, must be non-zero): the integral accumulates I*(Target-Input)*samplePeriod, then Output = P*(Target-Input) + integral - D*(Input-previous Input)/samplePeriod, with the integral and Output clamped to min and max. It stores Input as the previous input and returns p.
func (p *PID1D) Update(samplePeriod float32) *PID1D {
	E := p.Target - p.Input
	D := p.Input - p.lastInput

	p.iTerm = math.Clamp(p.iTerm+p.I*E*samplePeriod, p.min, p.max)
	p.Output = math.Clamp(p.P*E+p.iTerm-p.D*D/samplePeriod, p.min, p.max)

	p.lastInput = p.Input
	return p
}
