package timed

import (
	"math"
	"testing"

	types "github.com/itohio/EasyRobot/types/control"
)

func shape(t *testing.T, c types.EaseCurve) Shape {
	t.Helper()
	s, ok := Lookup(c)
	if !ok {
		t.Fatalf("Lookup(%v) not found", c)
	}
	return s
}

func near(got, want, tol float32) bool { return math.Abs(float64(got-want)) <= float64(tol) }

// A 60 degree MinimumJerk move is half way at half time and ends exactly on the target.
func TestMinimumJerkMoveHalfWayThenExactEnd(t *testing.T) {
	var m Move
	m.Begin(90, 150, 1, shape(t, types.EaseCurve_EASE_CURVE_MINIMUM_JERK))
	if a, done := m.Step(0.5); done || !near(a, 120, 1e-3) {
		t.Fatalf("at half time: angle %v done %v, want 120 and not done", a, done)
	}
	var last float32
	var done bool
	for i := 0; i < 200 && !done; i++ {
		last, done = m.Step(0.01)
	}
	if !done || last != 150 {
		t.Errorf("end: angle %v done %v, want exactly 150 and done", last, done)
	}
}

// A move of no duration has no time to move in: it jumps to the end.
func TestNoDurationJumpsToTheEnd(t *testing.T) {
	var m Move
	m.Begin(10, 50, 0, shape(t, types.EaseCurve_EASE_CURVE_LINEAR))
	if a, done := m.Step(0.01); !done || a != 50 {
		t.Errorf("Step = %v, %v, want 50 and done", a, done)
	}
}

// A new command mid-move restarts from where the joint is: the first sample is the angle it began from, and the move still
// ends on the new target.
func TestNewCommandMidMoveRestartsFromTheCurrentAngle(t *testing.T) {
	lin := shape(t, types.EaseCurve_EASE_CURVE_LINEAR)
	var m Move
	m.Begin(0, 100, 1, lin)
	cur, _ := m.Step(0.5)
	m.Begin(cur, 20, 1, lin)
	if a, done := m.Step(0); done || a != cur {
		t.Fatalf("first sample after the restart = %v (done %v), want the current angle %v", a, done, cur)
	}
	if a, done := m.Step(1); !done || a != 20 {
		t.Errorf("end of the restarted move = %v (done %v), want 20 and done", a, done)
	}
}

// The slope table is the curves' real steepest slopes: sampled, each is within 1 percent of the named value.
func TestMaxSlopeIsTheCurvesSteepestSlope(t *testing.T) {
	for c := types.EaseCurve_EASE_CURVE_MINIMUM_JERK; ; c++ {
		s, ok := Lookup(c)
		if !ok {
			if c == types.EaseCurve_EASE_CURVE_MINIMUM_JERK {
				t.Fatal("Lookup knows no curve")
			}
			break
		}
		const n = 20000
		var steepest float32
		for i := 0; i < n; i++ {
			a, b := float32(i)/n, float32(i+1)/n
			if slope := (s.Fn(b) - s.Fn(a)) * n; slope > steepest {
				steepest = slope
			}
		}
		if !near(steepest, s.MaxSlope, 0.01*s.MaxSlope) {
			t.Errorf("%v: sampled steepest slope %v, table says %v", c, steepest, s.MaxSlope)
		}
	}
}

// PeakSpeed is the speed the joint really reaches: 60 degrees in a second along MinimumJerk peaks at 60 x 1.875.
func TestPeakSpeedIsTheSpeedReached(t *testing.T) {
	var m Move
	m.Begin(0, 60, 1, shape(t, types.EaseCurve_EASE_CURVE_MINIMUM_JERK))
	const dt = 0.001
	var prev, peak float32
	for i := 0; i < 1000; i++ {
		a, _ := m.Step(dt)
		if v := (a - prev) / dt; v > peak {
			peak = v
		}
		prev = a
	}
	if p := m.PeakSpeed(); !near(p, 112.5, 0.01) || !near(peak, p, 0.01*p) {
		t.Errorf("PeakSpeed = %v, reached %v, want about 112.5", p, peak)
	}
}

// A curve value this build does not know is refused, not mapped to some other curve.
func TestUnknownCurveIsNotFound(t *testing.T) {
	if _, ok := Lookup(types.EaseCurve(99)); ok {
		t.Error("Lookup(99) found a curve")
	}
	if _, ok := Lookup(types.EaseCurve(-1)); ok {
		t.Error("Lookup(-1) found a curve")
	}
}
