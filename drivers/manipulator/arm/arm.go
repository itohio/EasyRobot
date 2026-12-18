// Package arm is the arm's control: the servo outputs, the host's config and targets, and the steps that move the joints.
// It holds no machine types, so the host can test it; the firmware gives it a board's pad table and the servo outputs.
// An Arm is not safe for concurrent use: the firmware calls it from one loop.
package arm

import (
	"errors"
	"fmt"
	"time"

	"github.com/itohio/EasyRobot/drivers/manipulator/limits"
	"github.com/itohio/EasyRobot/drivers/manipulator/pads"
	"github.com/itohio/EasyRobot/drivers/manipulator/timed"
	types "github.com/itohio/EasyRobot/types/control"
	types_math "github.com/itohio/EasyRobot/types/math"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
	vaj "github.com/itohio/EasyRobot/x/math/control/motion"
)

// Errors returned for a config or a target the arm refuses; the firmware logs them and keeps what it was doing.
var (
	// ErrCount is returned when a message names some other number of servos or angles than the arm has.
	ErrCount = errors.New("arm: the count does not match the arm's servos")
	// ErrPads is returned for a config that names pads other than the ones the arm drives.
	ErrPads = errors.New("arm: the config names pads the arm does not drive")
	// ErrMode is returned for a target mode the arm does not know: a newer host.
	ErrMode = errors.New("arm: unknown target mode")
	// ErrNoServos is returned for a config with no motors.
	ErrNoServos = errors.New("arm: the config has no motors")
	// ErrTooManyServos is returned for a config with more motors than MaxServos.
	ErrTooManyServos = errors.New("arm: the config has more motors than the arm can drive")
	// ErrDuplicatePad is returned for a config that puts two servos on one pad.
	ErrDuplicatePad = errors.New("arm: two servos on one pad")
	// ErrNoPWM is returned when the servo outputs cannot be opened on the config's pads: a pad has no PWM output.
	ErrNoPWM = errors.New("arm: a pad has no PWM output")
	// ErrNoEndEffector is returned for a target without an end effector position in a kinematics build.
	ErrNoEndEffector = errors.New("arm: the target has no end effector position")
)

// MaxServos is the most servos a config may name: a gait robot's twelve.
const MaxServos = 12

// Opener opens the servo outputs for motors, one output per motor on its pin.
type Opener func(motors []servo.Motor) (Output, error)

// Output is the servo outputs the arm drives: a pulse range per servo and one angle in degrees per servo.
type Output interface {
	// Configure sets the pulse range of each servo.
	Configure(motors []servo.Motor) error
	// Set drives each servo to its angle in degrees.
	Set(angles []float32) error
}

// Kinematics turns an end effector position into joint angles. The raw build has none.
type Kinematics interface {
	// Inverse returns joint angles in radians for the end effector position and orientation.
	Inverse(x, y, z float32, orientation *types_math.Quaternion) ([]float32, error)
}

// Arm is the arm's control state.
type Arm struct {
	pads xiao.PadMap
	open Opener
	out  Output
	pins []uint32

	// Kinematics, when set, makes TRACK and TIMED targets name an end effector pose instead of joint angles.
	Kinematics Kinematics

	motion []vaj.VAJ1D
	move   *timed.Controller
	speeds []float32
	// timedAngle and timedSpeeds are the TIMED step's output, and angles a target's, allocated once so a step allocates
	// nothing.
	timedAngle, timedSpeeds []float32
}

// New opens the servo outputs for initial and returns the arm. The arm holds no motion profile until the host's config
// arrives: the joints do not move until then.
func New(table xiao.PadMap, open Opener, initial []servo.Motor) (*Arm, error) {
	out, err := open(initial)
	if err != nil {
		return nil, err
	}
	n := len(initial)
	speeds, err := limits.Speeds(nil, n)
	if err != nil {
		return nil, err
	}
	pins := make([]uint32, n)
	for i := range initial {
		pins[i] = initial[i].Pin
	}
	return &Arm{
		pads:        table,
		open:        open,
		out:         out,
		pins:        pins,
		motion:      make([]vaj.VAJ1D, n),
		move:        timed.NewController(n),
		speeds:      speeds,
		timedAngle:  make([]float32, n),
		timedSpeeds: make([]float32, n),
	}, nil
}

// Servos is the number of servos the arm drives.
func (a *Arm) Servos() int { return len(a.motion) }

// Config applies the host's configuration: the pads the servos are on, the pulse range of each and the motion limits. A
// config the arm refuses changes nothing. A TIMED move under way ends where the arm is.
func (a *Arm) Config(config *types.ManipulatorConfig) error {
	if config == nil {
		return nil
	}
	if len(config.Motors) != len(a.motion) {
		return fmt.Errorf("%d motors for an arm of %d servos: %w", len(config.Motors), len(a.motion), ErrCount)
	}

	// The host names pads; this board's table turns them into chip pins. A config that names none is refused whole.
	motors, err := pads.Motors(a.pads, config.Motors)
	if err != nil {
		return err
	}
	// Configure keeps the outputs opened at start; a config naming other pads would be accepted and not driven, so it is
	// refused.
	for i := range motors {
		if motors[i].Pin != a.pins[i] {
			return fmt.Errorf("motor %d is on pin %d but the arm drives pin %d: %w", i, motors[i].Pin, a.pins[i], ErrPads)
		}
	}

	// The host's Motion limits apply per joint; limits the profile cannot take refuse the config before anything changes.
	profiles, err := limits.Profiles(config.Motion, len(motors))
	if err != nil {
		return err
	}
	speeds, err := limits.Speeds(config.Motion, len(motors))
	if err != nil {
		return err
	}

	if err := a.out.Configure(motors); err != nil {
		return fmt.Errorf("configure: %w", err)
	}

	// A TIMED move under way ends where the arm is, and later ones keep the new speed limits.
	a.move.Stop()
	a.speeds = speeds
	a.motion = profiles
	for i := range motors {
		a.motion[i].Input = motors[i].Default
		a.motion[i].Output = motors[i].Default
		a.motion[i].Target = motors[i].Default
	}
	return nil
}

// Target applies the host's target in its mode. A target the arm refuses changes nothing.
func (a *Arm) Target(target *types.ManipulatorTarget) error {
	if target == nil {
		return nil
	}
	angles, err := a.targetAngles(target)
	if err != nil {
		return err
	}

	switch target.Mode {
	case types.ManipulatorMode_MANIPULATOR_MODE_TRACK:
		// A TRACK target takes over from a TIMED move: the move's last angle and speed are already in motion, so the profile
		// carries on from them and brakes smoothly.
		a.move.Stop()
		for i := range a.motion {
			a.motion[i].Target = angles[i]
		}
	case types.ManipulatorMode_MANIPULATOR_MODE_TIMED:
		// The move starts from where the joints are now. A refused move changes nothing.
		for i := range a.motion {
			a.timedAngle[i] = a.motion[i].Output
		}
		if err := a.move.Begin(a.timedAngle, angles, target.DurationMs, target.Curve, a.speeds); err != nil {
			return err
		}
		for i := range a.motion {
			a.motion[i].Target = angles[i]
		}
	default:
		// DIRECT is reserved, and an unknown mode is a newer host: neither is guessed at.
		return fmt.Errorf("mode %d: %w", int32(target.Mode), ErrMode)
	}
	return nil
}

// targetAngles returns the joint angles in degrees a target asks for, from the end effector through the kinematics in the
// planar and DH builds and from joint_angles in the raw build. A joint the kinematics gives no angle for keeps its target.
func (a *Arm) targetAngles(target *types.ManipulatorTarget) ([]float32, error) {
	angles := make([]float32, len(a.motion))
	for i := range a.motion {
		angles[i] = a.motion[i].Target
	}

	if a.Kinematics != nil {
		if target.EndEffectorPosition == nil {
			return nil, ErrNoEndEffector
		}
		jointAngles, err := a.Kinematics.Inverse(
			target.EndEffectorPosition.X,
			target.EndEffectorPosition.Y,
			target.EndEffectorPosition.Z,
			target.EndEffectorOrientation,
		)
		if err != nil {
			return nil, fmt.Errorf("inverse kinematics: %w", err)
		}
		// Convert from radians to degrees
		for i := range angles {
			if i < len(jointAngles) {
				angles[i] = jointAngles[i] * 180.0 / 3.14159265359
			}
		}
		return angles, nil
	}

	if len(target.JointAngles) != len(a.motion) {
		return nil, fmt.Errorf("%d joint angles for an arm of %d servos: %w", len(target.JointAngles), len(a.motion), ErrCount)
	}
	copy(angles, target.JointAngles)
	return angles, nil
}

// Tick is the 50 Hz step: it advances a TIMED move by dt and drives the servos. It allocates nothing. The angle and speed go
// into motion too, so a TRACK target that arrives mid-move carries on from them.
func (a *Arm) Tick(dt time.Duration) error {
	if !a.move.Active() {
		return nil
	}
	a.move.Step(timed.Seconds(dt), a.timedAngle, a.timedSpeeds)
	for i := range a.motion {
		a.motion[i].Input = a.timedAngle[i]
		a.motion[i].Output = a.timedAngle[i]
		a.motion[i].Velocity = a.timedSpeeds[i]
		a.motion[i].Acceleration = 0
	}
	return a.out.Set(a.timedAngle)
}

// Track is the 10 Hz step: it moves the TRACK profiles by d and drives the servos, and returns the arm's state. While a TIMED
// move runs it owns the servos and the profiles are not updated.
func (a *Arm) Track(d time.Duration) (*types.ManipulatorState, error) {
	state := make([]float32, len(a.motion))
	velocities := make([]float32, len(a.motion))

	running := a.move.Active()
	for i := range a.motion {
		if !running {
			a.motion[i].Update(float32(d.Seconds()))
		}
		state[i] = a.motion[i].Output
		velocities[i] = a.motion[i].Velocity
	}
	var err error
	if !running {
		err = a.out.Set(state)
	}
	return &types.ManipulatorState{
		JointAngles:     state,
		JointVelocities: velocities,
		Timestamp:       time.Now().UnixNano(),
	}, err
}
