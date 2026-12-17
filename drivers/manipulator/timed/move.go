// Package timed is the arm's TIMED mode: a move that takes a given time along an ease curve, with every joint arriving
// together. It holds no machine types, so the host can test it; the firmware calls it.
package timed

import (
	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/math/ease"
)

// Shape is an ease curve with the steepest slope it has, which sets the fastest a joint moves along it.
type Shape struct {
	Fn       ease.Curve
	MaxSlope float32
}

// shapes is indexed by the curve named in a target. MaxSlope is the largest derivative of the curve's formula on [0,1]
// (a test samples each curve and holds the value to it):
//   - Linear: t, slope 1 everywhere.
//   - SmoothStep: 3t^2 - 2t^3, slope 6t(1-t), largest 1.5 at t = 1/2.
//   - MinimumJerk: 10t^3 - 15t^4 + 6t^5, slope 30t^2(1-t)^2, largest 30/16 = 1.875 at t = 1/2.
//   - Cosine: (1 - cos(pi t))/2, slope (pi/2) sin(pi t), largest pi/2 = 1.5708 at t = 1/2.
//   - InQuad t^2 and OutQuad t(2-t): slope 2t and 2(1-t), largest 2 (at t = 1 and t = 0). InOutQuad: slope 4t then 4(1-t),
//     largest 2 at t = 1/2.
//   - InCubic t^3 and OutCubic 1-(1-t)^3: slope 3t^2 and 3(1-t)^2, largest 3 (at t = 1 and t = 0). InOutCubic: slope 12t^2
//     then 12(1-t)^2, largest 3 at t = 1/2.
var shapes = [...]Shape{
	types.EaseCurve_EASE_CURVE_MINIMUM_JERK: {ease.MinimumJerk, 1.875},
	types.EaseCurve_EASE_CURVE_LINEAR:       {ease.Linear, 1},
	types.EaseCurve_EASE_CURVE_SMOOTH_STEP:  {ease.SmoothStep, 1.5},
	types.EaseCurve_EASE_CURVE_COSINE:       {ease.Cosine, 1.5707964},
	types.EaseCurve_EASE_CURVE_IN_QUAD:      {ease.InQuad, 2},
	types.EaseCurve_EASE_CURVE_OUT_QUAD:     {ease.OutQuad, 2},
	types.EaseCurve_EASE_CURVE_IN_OUT_QUAD:  {ease.InOutQuad, 2},
	types.EaseCurve_EASE_CURVE_IN_CUBIC:     {ease.InCubic, 3},
	types.EaseCurve_EASE_CURVE_OUT_CUBIC:    {ease.OutCubic, 3},
	types.EaseCurve_EASE_CURVE_IN_OUT_CUBIC: {ease.InOutCubic, 3},
}

// Lookup returns the shape of a curve named in a target. It reports false for a value this build does not know.
func Lookup(c types.EaseCurve) (Shape, bool) {
	if c < 0 || int(c) >= len(shapes) {
		return Shape{}, false
	}
	return shapes[c], true
}

// Move is one joint's timed move: from Start to End over Dur seconds along a curve. The zero Move has not begun.
type Move struct {
	Start, End float32
	Dur        float32
	shape      Shape
	t          float32
}

// Begin starts a move from the joint's current angle, so a new command mid-move restarts from where the joint is (the
// speed it had is dropped).
func (m *Move) Begin(from, to, dur float32, s Shape) {
	*m = Move{Start: from, End: to, Dur: dur, shape: s}
}

// Step advances the move by dt seconds and returns the angle to command; done is true once the end is reached. A move of
// no duration is done at once, at the end.
func (m *Move) Step(dt float32) (angle float32, done bool) {
	m.t += dt
	if m.Dur <= 0 || m.t >= m.Dur {
		return m.End, true
	}
	return ease.Mix(m.Start, m.End, m.t/m.Dur, m.shape.Fn), false
}

// PeakSpeed is the largest speed of the move in degrees per second: |End-Start| times the curve's steepest slope over Dur.
func (m *Move) PeakSpeed() float32 {
	d := m.End - m.Start
	if d < 0 {
		d = -d
	}
	return d * m.shape.MaxSlope / m.Dur
}
