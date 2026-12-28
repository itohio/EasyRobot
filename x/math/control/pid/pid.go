package pid

import (
	"github.com/itohio/EasyRobot/x/math/vec"
)

// PID is a per-channel PID controller over vectors with output clamping. Input and Target are set by the caller before Update; Output is written by Update. The derivative acts on the input change, not on the error.
type PID struct {
	P, I, D                          vec.Vector
	min, max                         vec.Vector
	Input, lastInput, Output, Target vec.Vector
	iTerm                            vec.Vector
}

// New returns a PID using p, i, d as the gains and min, max as the per-channel limits for both the integral term and the output. The vectors are retained, not copied. All five must have the same length, otherwise New panics with -1; Input, Output and Target start zeroed.
func New(p, i, d, min, max vec.Vector) PID {
	N := len(p)
	if N != len(i) || N != len(d) || N != len(min) || N != len(max) {
		panic(-1)
	}
	return PID{
		P:         p,
		I:         i,
		D:         d,
		min:       min,
		max:       max,
		Input:     vec.New(N),
		lastInput: vec.New(N),
		Output:    vec.New(N),
		Target:    vec.New(N),
		iTerm:     vec.New(N),
	}
}

// Reset sets the stored previous input to the current Input and zeroes the integral term; Output is left unchanged. It returns p.
func (p *PID) Reset() *PID {
	copy(p.lastInput, p.Input)
	p.iTerm.FillC(0)
	return p
}

// Update advances the controller by samplePeriod (seconds, must be non-zero: a zero panics in the derivative's division): the integral accumulates I*(Target-Input)*samplePeriod, then Output = P*(Target-Input) + integral - D*(Input-previous Input)/samplePeriod, with the integral and Output clamped to min and max. It stores Input as the previous input and returns p.
func (p *PID) Update(samplePeriod float32) *PID {

	E := p.Target.Clone().Sub(p.Input)
	D := p.Input.Clone().Sub(p.lastInput)

	p.iTerm.Add(p.I.Clone().Multiply(E).MulC(samplePeriod)).Clamp(p.min, p.max)
	p.Output.CopyFrom(0, p.P.Clone().Multiply(E).Add(p.iTerm).Sub(p.D.Clone().Multiply(D).DivC(samplePeriod)).Clamp(p.min, p.max))

	copy(p.lastInput, p.Input)
	return p
}
