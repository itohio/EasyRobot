package arm

import (
	"errors"
	"testing"
	"time"

	"github.com/itohio/EasyRobot/drivers/manipulator/timed"
	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/devices/servo"
)

// direct is a DIRECT target: the host streams joint angles and the arm applies them at its tick.
func direct(angles ...float32) *types.ManipulatorTarget {
	return &types.ManipulatorTarget{Mode: types.ManipulatorMode_MANIPULATOR_MODE_DIRECT, JointAngles: angles}
}

// stepOf is how far a joint may move in one tick at speed degrees per second.
func stepOf(speed float32) float32 { return speed * timed.Seconds(tick) }

// A DIRECT target is applied at the 50 Hz tick, not when it arrives, and a joint that is near its angle gets it exactly.
func TestDirectAppliesTheAnglesAtTheTick(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(direct(91, 89, 90.5)); err != nil {
		t.Fatalf("a DIRECT target of three angles for three servos: %v", err)
	}
	if len(o.sets) != 0 {
		t.Fatalf("the servos were driven when the target arrived, not at the tick")
	}
	if err := a.Tick(tick); err != nil {
		t.Fatal(err)
	}
	want := []float32{91, 89, 90.5}
	for i, got := range o.last() {
		if got != want[i] {
			t.Errorf("joint %d driven to %v, want %v", i, got, want[i])
		}
	}
}

// The host's Motion limits clamp DIRECT: a joint moves at most its speed limit times the tick, so a far angle is walked to,
// and the default limit applies when the host sent none.
func TestDirectIsClampedByTheHostsSpeedLimit(t *testing.T) {
	a, o := configured(t) // no Motion: the default 100 degrees per second
	if err := a.Target(direct(180, 0, 90)); err != nil {
		t.Fatal(err)
	}
	if err := a.Tick(tick); err != nil {
		t.Fatal(err)
	}
	step := stepOf(100)
	got := o.last()
	if got[0] != 90+step || got[1] != 90-step || got[2] != 90 {
		t.Fatalf("after one tick: %v, want [%v %v 90]", got, 90+step, 90-step)
	}

	// A host limit of 50 degrees per second halves the step.
	slow, so := newArm(t)
	cfg := threeMotors()
	for range cfg.Motors {
		cfg.Motion = append(cfg.Motion, &types.Constraints{MaxSpeed: 50, MaxAcceleration: 100, MaxJerk: 100})
	}
	if err := slow.Config(cfg); err != nil {
		t.Fatal(err)
	}
	if err := slow.Target(direct(180, 90, 90)); err != nil {
		t.Fatal(err)
	}
	if err := slow.Tick(tick); err != nil {
		t.Fatal(err)
	}
	if got := so.last()[0]; got != 90+stepOf(50) {
		t.Fatalf("with a 50 degree/s limit: %v, want %v", got, 90+stepOf(50))
	}
}

// A message with the wrong number of angles is refused, and the arm goes on with what it had.
func TestDirectRefusesTheWrongAngleCount(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(direct(91, 91, 91)); err != nil {
		t.Fatal(err)
	}
	for _, angles := range [][]float32{{1, 2}, {1, 2, 3, 4}, nil} {
		if err := a.Target(direct(angles...)); !errors.Is(err, ErrCount) {
			t.Errorf("%d angles for three servos: %v, want %v", len(angles), err, ErrCount)
		}
	}
	if err := a.Tick(tick); err != nil {
		t.Fatal(err)
	}
	if got := o.last()[0]; got != 91 {
		t.Fatalf("a refused message changed the setpoint: joint 0 at %v, want 91", got)
	}
}

// While DIRECT runs it owns the servos: the TRACK step does not pull the joints toward an old TRACK target. A TRACK target
// takes them back, carrying on from where DIRECT left them.
func TestDirectOwnsTheServosUntilATrackTargetTakesOver(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(&types.ManipulatorTarget{JointAngles: []float32{150, 90, 90}}); err != nil { // TRACK
		t.Fatal(err)
	}
	if err := a.Target(direct(95, 90, 90)); err != nil {
		t.Fatal(err)
	}
	for i := 0; i < 5; i++ {
		if err := a.Tick(tick); err != nil {
			t.Fatal(err)
		}
	}
	n := len(o.sets)
	state, err := a.Track(100 * time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if len(o.sets) != n || state.JointAngles[0] != 95 {
		t.Fatalf("the TRACK step touched the servos during DIRECT: %d sets (was %d), joint 0 at %v, want 95", len(o.sets), n, state.JointAngles[0])
	}

	if err := a.Target(&types.ManipulatorTarget{JointAngles: []float32{100, 90, 90}}); err != nil {
		t.Fatal(err)
	}
	state, err = a.Track(100 * time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if got := state.JointAngles[0]; !(got > 95 && got <= 100) {
		t.Fatalf("after a TRACK target the joint is at %v, want it moving on from 95 toward 100", got)
	}
}

// A new config ends DIRECT, as it ends a TIMED move: the tick no longer drives the servos.
func TestAConfigEndsDirect(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(direct(100, 100, 100)); err != nil {
		t.Fatal(err)
	}
	if err := a.Config(threeMotors()); err != nil {
		t.Fatal(err)
	}
	n := len(o.sets)
	if err := a.Tick(tick); err != nil || len(o.sets) != n {
		t.Fatalf("a tick after a config drove the servos (err %v)", err)
	}
}

// nullOut drives nothing and keeps nothing, so a measurement counts the arm's allocations and not the test's.
type nullOut struct{}

func (nullOut) Set([]float32) error { return nil }

// The DIRECT tick runs 50 times a second on a chip with a few hundred bytes to spare: it allocates nothing, with 12 servos.
func TestTheDirectTickAllocatesNothing(t *testing.T) {
	table := gaitTable()
	a, err := New(table, func([]servo.Motor) (Output, error) { return nullOut{}, nil }, []servo.Motor{servo.NewMotorConfig(servo.WithPin(table[0].Pin))})
	if err != nil {
		t.Fatal(err)
	}
	if err := a.Config(configOn(table, MaxServos)); err != nil {
		t.Fatal(err)
	}
	angles := make([]float32, MaxServos)
	for i := range angles {
		angles[i] = 120
	}
	if err := a.Target(direct(angles...)); err != nil {
		t.Fatal(err)
	}
	if n := testing.AllocsPerRun(100, func() { _ = a.Tick(tick) }); n != 0 {
		t.Fatalf("a DIRECT tick allocates %v times, want 0", n)
	}
}
