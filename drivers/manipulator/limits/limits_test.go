package limits

import (
	"errors"
	"math"
	"testing"

	types "github.com/itohio/EasyRobot/types/control"
	vaj "github.com/itohio/EasyRobot/x/math/control/motion"
)

const dt = 0.001

// peaks drives a profile from 0 to a far target for a while and returns the largest speed and acceleration it reached.
// A profile limited to v, a, j reaches v and a and no more: the profile is time-optimal, so it touches each limit.
func peaks(p vaj.VAJ1D, secs float32) (v, a float32) {
	p.Target = 1e6
	for t := float32(0); t < secs; t += dt {
		p.Update(dt)
		if p.Velocity > v {
			v = p.Velocity
		}
		if p.Acceleration > a {
			a = p.Acceleration
		}
	}
	return v, a
}

func near(got, want float32) bool { return math.Abs(float64(got-want)) <= 0.01*float64(want) }

func c(v, a, j float32) *types.Constraints {
	return &types.Constraints{MaxSpeed: v, MaxAcceleration: a, MaxJerk: j}
}

func TestEachJointRunsWithItsOwnHostLimits(t *testing.T) {
	got, err := Profiles([]*types.Constraints{c(50, 200, 1000), c(20, 40, 400), c(80, 160, 800)}, 3)
	if err != nil || len(got) != 3 {
		t.Fatalf("Profiles = %d profiles, %v", len(got), err)
	}
	for i, w := range [][2]float32{{50, 200}, {20, 40}, {80, 160}} {
		if v, a := peaks(got[i], 5); !near(v, w[0]) || !near(a, w[1]) {
			t.Errorf("joint %d peaks at speed %.2f, acceleration %.2f, want %.0f and %.0f", i, v, a, w[0], w[1])
		}
	}
}

// An old host sends no Motion, or an all-zero entry (proto3 cannot tell zero from unset): the profile keeps today's 100/100/100.
func TestNoMotionKeepsTheDefaults(t *testing.T) {
	for name, m := range map[string][]*types.Constraints{
		"absent": nil, "empty": {}, "all zero": {{}, {}, {}}, "nil entries": {nil, nil, nil},
	} {
		got, err := Profiles(m, 3)
		if err != nil || len(got) != 3 {
			t.Fatalf("%s: %d profiles, %v", name, len(got), err)
		}
		for i := range got {
			if v, a := peaks(got[i], 5); !near(v, DefaultSpeed) || !near(a, DefaultAcceleration) {
				t.Errorf("%s joint %d peaks at %.1f / %.1f, want the defaults %.0f / %.0f", name, i, v, a, DefaultSpeed, DefaultAcceleration)
			}
		}
	}
}

// A limit the profile cannot take is refused with its joint and field, never clamped: VAJ1D turns a zero, negative or NaN
// limit into a profile that never moves (vaj1d.go, "Limits"), and +Inf removes the limit.
func TestALimitTheProfileCannotTakeIsRefused(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	for name, m := range map[string]*types.Constraints{
		"negative speed":         c(-1, 10, 10),
		"negative acceleration":  c(10, -1, 10),
		"negative jerk":          c(10, 10, -1),
		"NaN speed":              c(nan, 10, 10),
		"NaN jerk":               c(10, 10, nan),
		"infinite speed":         c(inf, 10, 10),
		"zero jerk with a speed": c(10, 10, 0),
		"zero speed with a jerk": c(0, 10, 10),
	} {
		got, err := Profiles([]*types.Constraints{c(50, 50, 50), m}, 2)
		if !errors.Is(err, ErrBadLimit) {
			t.Errorf("%s: error = %v, want ErrBadLimit", name, err)
		}
		if got != nil {
			t.Errorf("%s: a refused config returned %d profiles, want none", name, len(got))
		}
	}
}

func TestLimitsForTheWrongNumberOfJointsAreRefused(t *testing.T) {
	for _, n := range []int{1, 2, 4} {
		m := make([]*types.Constraints, n)
		for i := range m {
			m[i] = c(10, 10, 10)
		}
		if got, err := Profiles(m, 3); !errors.Is(err, ErrCount) || got != nil {
			t.Errorf("%d limits for 3 joints: %v, %v, want ErrCount and none", n, got, err)
		}
	}
}

// TIMED moves are held to the same speed limit VAJ1D gets: Speeds returns the host's max_speed per joint, with the same
// defaults and the same refusals as Profiles.
func TestSpeedsAreTheHostsMaxSpeedPerJoint(t *testing.T) {
	got, err := Speeds([]*types.Constraints{c(50, 200, 1000), c(20, 40, 400), c(80, 160, 800)}, 3)
	if err != nil || len(got) != 3 || got[0] != 50 || got[1] != 20 || got[2] != 80 {
		t.Errorf("Speeds = %v, %v, want [50 20 80]", got, err)
	}
	for name, m := range map[string][]*types.Constraints{"absent": nil, "all zero": {{}, {}, {}}, "nil entries": {nil, nil, nil}} {
		got, err := Speeds(m, 3)
		if err != nil || len(got) != 3 || got[0] != DefaultSpeed || got[1] != DefaultSpeed || got[2] != DefaultSpeed {
			t.Errorf("%s: Speeds = %v, %v, want the default %v for each joint", name, got, err, DefaultSpeed)
		}
	}
	if got, err := Speeds([]*types.Constraints{c(50, 50, 50), c(-1, 10, 10)}, 2); !errors.Is(err, ErrBadLimit) || got != nil {
		t.Errorf("bad limit: %v, %v, want ErrBadLimit and none", got, err)
	}
	if got, err := Speeds([]*types.Constraints{c(1, 1, 1)}, 3); !errors.Is(err, ErrCount) || got != nil {
		t.Errorf("wrong count: %v, %v, want ErrCount and none", got, err)
	}
}
