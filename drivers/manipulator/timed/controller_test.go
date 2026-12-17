package timed

import (
	"errors"
	"math"
	"testing"

	types "github.com/itohio/EasyRobot/types/control"
)

const mj = types.EaseCurve_EASE_CURVE_MINIMUM_JERK

func limits3(v float32) []float32 { return []float32{v, v, v} }
func limits1(v float32) []float32 { return []float32{v} }

// A move that would pass a joint's speed limit is refused, never stretched: 90 degrees in a second along MinimumJerk peaks
// at 168.75 degrees per second, over 100.
func TestOverTheSpeedLimitIsRefused(t *testing.T) {
	c := NewController(3)
	err := c.Begin([]float32{0, 0, 0}, []float32{90, 10, 10}, 1000, mj, limits3(100))
	if !errors.Is(err, ErrOverLimit) {
		t.Fatalf("Begin = %v, want ErrOverLimit", err)
	}
	if c.Active() {
		t.Error("a refused command started a move")
	}
	// Twice the time is within the limit: 84.4 degrees per second.
	if err := c.Begin([]float32{0, 0, 0}, []float32{90, 10, 10}, 2000, mj, limits3(100)); err != nil || !c.Active() {
		t.Errorf("Begin over 2 s = %v (active %v), want it accepted", err, c.Active())
	}
}

// The check is on each joint against its own limit, and the message names the joint.
func TestTheSlowJointsLimitRefusesAndIsNamed(t *testing.T) {
	c := NewController(3)
	err := c.Begin([]float32{0, 0, 0}, []float32{30, 30, 30}, 1000, mj, []float32{100, 50, 100})
	if !errors.Is(err, ErrOverLimit) || err == nil || !contains(err.Error(), "joint 1") {
		t.Errorf("Begin = %v, want ErrOverLimit naming joint 1", err)
	}
}

func contains(s, sub string) bool {
	for i := 0; i+len(sub) <= len(s); i++ {
		if s[i:i+len(sub)] == sub {
			return true
		}
	}
	return false
}

// A peak speed exactly at the limit is allowed: 60 degrees in a second along MinimumJerk is 112.5.
func TestASpeedExactlyAtTheLimitIsAllowed(t *testing.T) {
	c := NewController(1)
	if err := c.Begin([]float32{0}, []float32{60}, 1000, mj, []float32{112.5}); err != nil {
		t.Errorf("Begin at the limit = %v, want accepted", err)
	}
}

// Every other bad command is refused with its own error.
func TestBadCommandsAreRefused(t *testing.T) {
	nan := float32(math.NaN())
	inf := float32(math.Inf(1))
	z3 := []float32{0, 0, 0}
	for name, tc := range map[string]struct {
		from, to []float32
		ms       uint32
		curve    types.EaseCurve
		speed    []float32
		want     error
	}{
		"zero duration":     {z3, []float32{1, 1, 1}, 0, mj, limits3(100), ErrDuration},
		"unknown curve":     {z3, []float32{1, 1, 1}, 1000, types.EaseCurve(99), limits3(100), ErrCurve},
		"too few targets":   {z3, []float32{1, 1}, 1000, mj, limits3(100), ErrCount},
		"too few limits":    {z3, []float32{1, 1, 1}, 1000, mj, limits3(100)[:2], ErrCount},
		"NaN target":        {z3, []float32{1, nan, 1}, 1000, mj, limits3(100), ErrNotFinite},
		"infinite target":   {z3, []float32{1, 1, inf}, 1000, mj, limits3(100), ErrNotFinite},
		"NaN current angle": {[]float32{0, 0, nan}, []float32{1, 1, 1}, 1000, mj, limits3(100), ErrNotFinite},
	} {
		c := NewController(3)
		if err := c.Begin(tc.from, tc.to, tc.ms, tc.curve, tc.speed); !errors.Is(err, tc.want) || c.Active() {
			t.Errorf("%s: Begin = %v (active %v), want %v and no move", name, err, c.Active(), tc.want)
		}
	}
}

// A refused command leaves a running move alone.
func TestARefusedCommandLeavesTheRunningMoveAlone(t *testing.T) {
	c := NewController(1)
	if err := c.Begin([]float32{0}, []float32{50}, 2000, mj, limits1(100)); err != nil {
		t.Fatal(err)
	}
	ang, vel := make([]float32, 1), make([]float32, 1)
	c.Step(0.5, ang, vel)
	if err := c.Begin(ang, []float32{-80}, 100, mj, limits1(100)); !errors.Is(err, ErrOverLimit) {
		t.Fatalf("Begin = %v, want ErrOverLimit", err)
	}
	var running bool = true
	for i := 0; i < 500 && running; i++ {
		running = c.Step(0.01, ang, vel)
	}
	if running || ang[0] != 50 {
		t.Errorf("the original move ended at %v (running %v), want 50", ang[0], running)
	}
}

// All the joints of one command share one duration: they reach their targets on the same step, however far each goes, and
// none is at its target before that.
func TestJointsArriveTogether(t *testing.T) {
	to := []float32{90, 30, 5}
	c := NewController(3)
	if err := c.Begin([]float32{0, 0, 0}, to, 2000, mj, limits3(100)); err != nil {
		t.Fatal(err)
	}
	ang, vel := make([]float32, 3), make([]float32, 3)
	steps := 0
	for {
		steps++
		running := c.Step(0.02, ang, vel)
		if !running {
			break
		}
		for i := range ang {
			if ang[i] == to[i] {
				t.Fatalf("joint %d reached %v at step %d, before the move ended", i, to[i], steps)
			}
		}
		if steps > 200 {
			t.Fatal("the move did not end")
		}
	}
	for i := range ang {
		if ang[i] != to[i] {
			t.Errorf("joint %d ended at %v, want exactly %v", i, ang[i], to[i])
		}
	}
	if steps < 99 || steps > 101 {
		t.Errorf("a 2 s move in 20 ms steps took %d steps, want 100", steps)
	}
}

// The speed written out is the speed the joint moves at; it peaks at the check's PeakSpeed.
func TestVelocityOutIsTheSpeedMoved(t *testing.T) {
	c := NewController(1)
	if err := c.Begin([]float32{0}, []float32{60}, 1000, mj, limits1(200)); err != nil {
		t.Fatal(err)
	}
	ang, vel := make([]float32, 1), make([]float32, 1)
	var peak float32
	for running := true; running; {
		running = c.Step(0.01, ang, vel)
		if vel[0] > peak {
			peak = vel[0]
		}
	}
	if math.Abs(float64(peak-112.5)) > 1.5 {
		t.Errorf("peak speed out = %v, want about 112.5", peak)
	}
}

// After Stop, or with no move, Step touches nothing.
func TestStepWithNoMoveWritesNothing(t *testing.T) {
	c := NewController(1)
	ang, vel := []float32{7}, []float32{8}
	if c.Step(0.02, ang, vel) || ang[0] != 7 || vel[0] != 8 {
		t.Error("Step with no move wrote or reported running")
	}
	if err := c.Begin([]float32{0}, []float32{10}, 1000, mj, limits1(100)); err != nil {
		t.Fatal(err)
	}
	c.Stop()
	if c.Active() || c.Step(0.02, ang, vel) || ang[0] != 7 {
		t.Error("Step after Stop wrote or reported running")
	}
}
