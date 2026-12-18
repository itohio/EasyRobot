package arm

import (
	"errors"
	"math"
	"testing"
	"time"

	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
)

// tick is the arm loop's period, 50 Hz.
const tick = 20 * time.Millisecond

// padTable is the table the tests resolve pads with: the XIAO RP2040's.
var padTable = xiao.PadsRP2040

// out is a fake Output that records what the arm drives.
type out struct {
	configured [][]servo.Motor
	sets       [][]float32
	err        error
}

func (o *out) Configure(m []servo.Motor) error {
	o.configured = append(o.configured, append([]servo.Motor(nil), m...))
	return o.err
}

func (o *out) Set(a []float32) error {
	o.sets = append(o.sets, append([]float32(nil), a...))
	return o.err
}

func (o *out) last() []float32 { return o.sets[len(o.sets)-1] }

// threeServos is the arm's start-up: three servos on pads D8, D9 and D10 of the RP2040 (GPIO 2, 4, 3).
func threeServos() []servo.Motor {
	return []servo.Motor{
		servo.NewMotorConfig(servo.WithPin(2)),
		servo.NewMotorConfig(servo.WithPin(4)),
		servo.NewMotorConfig(servo.WithPin(3)),
	}
}

func newArm(t *testing.T) (*Arm, *out) {
	t.Helper()
	o := &out{}
	a, err := New(padTable, func([]servo.Motor) (Output, error) { return o, nil }, threeServos())
	if err != nil {
		t.Fatal(err)
	}
	return a, o
}

func motorConfig(pad string) *types.ServoMotorConfig {
	return &types.ServoMotorConfig{Pad: pad, MinUs: 500, MaxUs: 2500, DefaultUs: 1500, MaxAngle: 180, DefaultAngle: 90}
}

func threeMotors() *types.ManipulatorConfig {
	return &types.ManipulatorConfig{Motors: []*types.ServoMotorConfig{motorConfig("D8"), motorConfig("D9"), motorConfig("D10")}}
}

func configured(t *testing.T) (*Arm, *out) {
	t.Helper()
	a, o := newArm(t)
	if err := a.Config(threeMotors()); err != nil {
		t.Fatal(err)
	}
	return a, o
}

// The config's pads become pins through the board's table, and the joints start at the servo's default angle.
func TestConfigResolvesPadsAndStartsAtTheDefaultAngle(t *testing.T) {
	a, o := configured(t)
	if len(o.configured) != 1 {
		t.Fatalf("Configure called %d times, want 1", len(o.configured))
	}
	for i, wantPin := range []uint32{2, 4, 3} {
		if got := o.configured[0][i].Pin; got != wantPin {
			t.Errorf("motor %d on pin %d, want %d", i, got, wantPin)
		}
	}
	state, err := a.Track(100 * time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	for i, got := range state.JointAngles {
		if got != 90 {
			t.Errorf("joint %d at %v, want the default angle 90", i, got)
		}
	}
}

// A config the arm refuses changes nothing: no output is configured.
func TestARefusedConfigChangesNothing(t *testing.T) {
	a, o := newArm(t)
	cfg := threeMotors()
	cfg.Motors[1].Pad = "D7" // another pad than the arm drives
	if err := a.Config(cfg); !errors.Is(err, ErrPads) {
		t.Fatalf("Config = %v, want %v", err, ErrPads)
	}
	cfg.Motors[1].Pad = ""
	if err := a.Config(cfg); err == nil {
		t.Fatal("a motor that names no pad was accepted")
	}
	if len(o.configured) != 0 {
		t.Fatalf("a refused config configured the outputs %d times", len(o.configured))
	}
}

// TRACK carries the joints to the target through their limits, and drives the servos.
func TestTrackMovesTheJointsToTheTarget(t *testing.T) {
	a, o := configured(t)
	if err := a.Target(&types.ManipulatorTarget{JointAngles: []float32{100, 90, 80}}); err != nil {
		t.Fatal(err)
	}
	var angle float32
	for i := 0; i < 300; i++ {
		state, err := a.Track(100 * time.Millisecond)
		if err != nil {
			t.Fatal(err)
		}
		angle = state.JointAngles[0]
	}
	if math.Abs(float64(angle-100)) > 0.5 {
		t.Fatalf("after 30 s joint 0 is at %v, want 100", angle)
	}
	if got := o.last()[0]; got != angle {
		t.Fatalf("the servo was driven to %v, the state says %v", got, angle)
	}
}

// TIMED moves the joints to the target in the asked time, and ends exactly on it.
func TestTimedArrivesInTheAskedTime(t *testing.T) {
	a, o := configured(t)
	err := a.Target(&types.ManipulatorTarget{
		Mode: types.ManipulatorMode_MANIPULATOR_MODE_TIMED, DurationMs: 1000, JointAngles: []float32{120, 90, 60},
	})
	if err != nil {
		t.Fatal(err)
	}
	// 50 ticks of 20 ms is the move's second; float32 time may need one more tick to reach it.
	for i := 0; i < 51; i++ {
		if err := a.Tick(tick); err != nil {
			t.Fatal(err)
		}
	}
	want := []float32{120, 90, 60}
	for i, got := range o.last() {
		if got != want[i] {
			t.Errorf("joint %d ends at %v, want %v", i, got, want[i])
		}
	}
	n := len(o.sets)
	if err := a.Tick(tick); err != nil || len(o.sets) != n {
		t.Fatalf("a tick after the move drove the servos again (err %v)", err)
	}
}

// A TIMED move faster than a joint's limit is refused and nothing moves.
func TestATimedMovePastTheSpeedLimitIsRefused(t *testing.T) {
	a, o := configured(t)
	err := a.Target(&types.ManipulatorTarget{
		Mode: types.ManipulatorMode_MANIPULATOR_MODE_TIMED, DurationMs: 100, JointAngles: []float32{180, 90, 90},
	})
	if err == nil {
		t.Fatal("a 90 degree move in 100 ms was accepted")
	}
	if err := a.Tick(tick); err != nil || len(o.sets) != 0 {
		t.Fatalf("a refused move drove the servos (err %v)", err)
	}
}

// The raw build takes joint_angles: a count that is not the arm's is refused, and so is a mode the arm does not know.
func TestATargetOfTheWrongShapeIsRefused(t *testing.T) {
	a, _ := configured(t)
	if err := a.Target(&types.ManipulatorTarget{JointAngles: []float32{1, 2}}); !errors.Is(err, ErrCount) {
		t.Errorf("two angles for three servos: %v, want %v", err, ErrCount)
	}
	err := a.Target(&types.ManipulatorTarget{Mode: types.ManipulatorMode(99), JointAngles: []float32{1, 2, 3}})
	if !errors.Is(err, ErrMode) {
		t.Errorf("unknown mode: %v, want %v", err, ErrMode)
	}
}
