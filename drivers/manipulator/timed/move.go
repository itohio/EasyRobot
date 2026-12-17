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

// Lookup returns the shape of a curve named in a target. It reports false for a value this build does not know.
func Lookup(c types.EaseCurve) (Shape, bool) { return Shape{}, false }

// Move is one joint's timed move: from Start to End over Dur seconds along a curve.
type Move struct {
	Start, End float32
	Dur        float32
	shape      Shape
	t          float32
}

// Begin starts a move from the joint's current angle.
func (m *Move) Begin(from, to, dur float32, s Shape) {}

// Step advances the move by dt seconds and returns the angle to command; done is true once the end is reached.
func (m *Move) Step(dt float32) (angle float32, done bool) { return 0, false }

// PeakSpeed is the largest speed of the move in degrees per second: |End-Start| times the curve's steepest slope over Dur.
func (m *Move) PeakSpeed() float32 { return 0 }
