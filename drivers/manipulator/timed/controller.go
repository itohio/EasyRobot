package timed

import (
	"errors"
	"fmt"

	types "github.com/itohio/EasyRobot/types/control"
)

// Errors returned for a TIMED command the arm refuses; the arm logs them and keeps what it was doing.
var (
	// ErrDuration is returned for a duration of zero: there is no time to move in.
	ErrDuration = errors.New("timed: the duration must be above zero")
	// ErrCurve is returned for a curve this build does not know.
	ErrCurve = errors.New("timed: unknown curve")
	// ErrCount is returned when the command, the limits or the arm disagree on the number of joints.
	ErrCount = errors.New("timed: the joint counts disagree")
	// ErrNotFinite is returned for an angle that is NaN or infinite.
	ErrNotFinite = errors.New("timed: an angle is not a finite number")
	// ErrOverLimit is returned when the move would pass a joint's speed limit. The duration is not lengthened.
	ErrOverLimit = errors.New("timed: the move is faster than a joint's speed limit")
)

// Controller runs one TIMED command over all joints: they share one duration, so they arrive together.
type Controller struct {
	moves  []Move
	active bool
}

// NewController returns a controller for an arm of joints joints.
func NewController(joints int) *Controller { return &Controller{moves: make([]Move, joints)} }

// Active reports whether a move is running.
func (c *Controller) Active() bool { return c.active }

// Begin starts a move of every joint from its angle in from to its angle in to, over durationMs milliseconds along curve.
// speed holds each joint's speed limit in degrees per second. A move that would pass a limit is refused, and so is any
// other bad command; a refused command changes nothing, and a move already running goes on.
func (c *Controller) Begin(from, to []float32, durationMs uint32, curve types.EaseCurve, speed []float32) error {
	n := len(c.moves)
	if len(from) != n || len(to) != n || len(speed) != n {
		return fmt.Errorf("%d current angles, %d targets and %d limits for %d joints: %w", len(from), len(to), len(speed), n, ErrCount)
	}
	if durationMs == 0 {
		return ErrDuration
	}
	shape, ok := Lookup(curve)
	if !ok {
		return fmt.Errorf("curve %d: %w", int32(curve), ErrCurve)
	}
	dur := float32(durationMs) / 1000
	// Check every joint before changing any, so a refused command changes nothing.
	for i := range c.moves {
		if !finite(from[i]) || !finite(to[i]) {
			return fmt.Errorf("joint %d: %w", i, ErrNotFinite)
		}
		m := Move{Start: from[i], End: to[i], Dur: dur, shape: shape}
		if peak := m.PeakSpeed(); peak > speed[i] {
			return fmt.Errorf("joint %d would peak at %.1f deg/s, its limit is %.1f: %w", i, peak, speed[i], ErrOverLimit)
		}
	}
	for i := range c.moves {
		c.moves[i].Begin(from[i], to[i], dur, shape)
	}
	c.active = true
	return nil
}

// Stop ends the running move where it is.
func (c *Controller) Stop() { c.active = false }

// Step advances the running move by dt seconds. It writes each joint's angle to angle and its speed in degrees per second
// to velocity, and reports whether the move is still running: false after the step that reaches the end. With no move
// running it writes nothing.
func (c *Controller) Step(dt float32, angle, velocity []float32) (running bool) {
	if !c.active {
		return false
	}
	running = false
	for i := range c.moves {
		a, done := c.moves[i].Step(dt)
		if dt > 0 {
			velocity[i] = (a - angle[i]) / dt
		} else {
			velocity[i] = 0
		}
		angle[i] = a
		running = running || !done
	}
	c.active = running
	return running
}

// finite reports whether x is neither NaN nor infinite.
func finite(x float32) bool { return x-x == 0 }
