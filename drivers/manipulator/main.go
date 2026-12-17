//go:build (sam && xiao) || xiao_rp2040

// NOTE: This package is designed for building only on TinyGo for the Seeed Studio XIAO series microcontroller.
// See https://tinygo.org/ for details on building and flashing.
// Usage:
//   - Raw mode: tinygo flash -target=xiao . (or -target=xiao-rp2040)
//   - Planar mode: tinygo flash -target=xiao -tags planar .
//   - DH mode: tinygo flash -target=xiao -tags dh .
//
// The board differences are the two board_*.go files: the serial port and the pad → chip-pin table.

package main

import (
	"context"
	"machine"
	"sync"
	"time"

	"github.com/itohio/dndm"
	"github.com/itohio/dndm/x/bus"

	"github.com/itohio/EasyRobot/drivers/manipulator/limits"
	"github.com/itohio/EasyRobot/drivers/manipulator/link"
	"github.com/itohio/EasyRobot/drivers/manipulator/pads"
	"github.com/itohio/EasyRobot/drivers/manipulator/timed"
	types "github.com/itohio/EasyRobot/types/control"
	types_math "github.com/itohio/EasyRobot/types/math"
	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
	vaj "github.com/itohio/EasyRobot/x/math/control/motion"
)

var (
	manipulatorConfig = []servo.Motor{
		servo.NewMotorConfig(servo.WithPin(uint32(machine.D8))),
		servo.NewMotorConfig(servo.WithPin(uint32(machine.D9))),
		servo.NewMotorConfig(servo.WithPin(uint32(machine.D10))),
	}
	motion = []vaj.VAJ1D{
		{},
		{},
		{},
	}

	// TIMED moves (the timed package): the running move, each joint's speed limit, and the angles and speeds the 50 Hz
	// step writes. Allocated once, so the step allocates nothing. All guarded by motionLock.
	timedMove   = timed.NewController(len(manipulatorConfig))
	timedSpeed  []float32
	timedAngle  = make([]float32, len(manipulatorConfig))
	timedSpeeds = make([]float32, len(manipulatorConfig))

	manipulator *servo.ServoArray
	motionLock  sync.Mutex
	kinematics  kinematicsInterface // Set in handleKinematicsConfig for planar/dh modes
)

// getIntentPath returns the DNDM intent path based on build tags
func getIntentPath() string {
	// Build tags determine the mode:
	// - planar tag: planar mode
	// - dh tag: DH mode
	// - neither: raw mode
	// This is evaluated at compile time, so each build will have the correct path
	return getIntentPathImpl()
}

// kinematicsInterface is implemented by planar and dh kinematics
type kinematicsInterface interface {
	// Inverse calculates joint angles from end effector position
	// Returns joint angles in radians
	Inverse(targetX, targetY, targetZ float32, orientation *types_math.Quaternion) ([]float32, error)
	// Forward calculates end effector position from joint angles (for validation)
	Forward(jointAngles []float32) (x, y, z float32, err error)
}

func blink(led machine.Pin, t time.Duration) {
	for {
		time.Sleep(t)
		led.Set(!led.Get())
	}
}

func main() {
	led := machine.LED
	led.Configure(machine.PinConfig{Mode: machine.PinOutput})
	uart.Configure(machine.UARTConfig{TX: tx, RX: rx})

	defer blink(led, time.Millisecond*1500)

	var err error

	// Until the host sends a Motion, TIMED moves are held to the default speed limit.
	timedSpeed, err = limits.Speeds(nil, len(manipulatorConfig))
	if err != nil {
		println("Failed to set speed limits:", err.Error())
		return
	}

	// Create PWM device for servos
	pwm := xiao.NewPWMDevice()

	// Create servo array for array of servos
	manipulator, err = servo.NewServoArray(pwm, manipulatorConfig)
	if err != nil {
		println("Failed to create servo array:", err.Error())
		return
	}

	ctx := context.Background()

	// Setup DNDM router with serial endpoint
	router, err := setupRouter(ctx)
	if err != nil {
		println("Failed to setup router:", err.Error())
		return
	}
	defer router.Close()

	// Declare intent based on build mode
	intentPath := getIntentPath()
	println("Manipulator mode:", intentPath)

	// Declare intent
	stateProducer, err := bus.NewProducer[*types.ManipulatorState](ctx, router, intentPath)
	if err != nil {
		println("Failed to create state producer:", err.Error())
		return
	}
	defer stateProducer.Close()

	// Subscribe to config messages (required for all modes, but joints config only needed for planar/dh)
	configPath := intentPath + ".config"
	configConsumer, err := bus.NewConsumer[*types.ManipulatorConfig](ctx, router, configPath)
	if err != nil {
		println("Failed to create config consumer:", err.Error())
		return
	}
	defer configConsumer.Close()

	// Subscribe to target messages
	targetPath := intentPath + ".target"
	targetConsumer, err := bus.NewConsumer[*types.ManipulatorTarget](ctx, router, targetPath)
	if err != nil {
		println("Failed to create target consumer:", err.Error())
		return
	}
	defer targetConsumer.Close()

	println("Manipulator initialized with intent:", intentPath)

	// Start config handler
	go func() {
		for {
			select {
			case <-ctx.Done():
				return
			default:
				config, err := configConsumer.Receive(ctx)
				if err != nil {
					println("Config receive error:", err.Error())
					continue
				}
				handleConfig(config)
			}
		}
	}()

	// Start target handler
	go func() {
		for {
			select {
			case <-ctx.Done():
				return
			default:
				target, err := targetConsumer.Receive(ctx)
				if err != nil {
					println("Target receive error:", err.Error())
					continue
				}
				handleTarget(target)
			}
		}
	}()

	// Main loop at 50 Hz: a TIMED move steps on every tick; TRACK and the state message run on every fifth, 10 Hz as before.
	ticker := time.NewTicker(timed.TimedPeriod)
	defer ticker.Stop()

	var clock timed.Clock
	last := time.Now()
	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			t := time.Now()
			stepTimed(timed.Seconds(t.Sub(last)))
			last = t
			if clock.Tick() {
				state := updateMotion()
				if state != nil {
					if err := stateProducer.Send(ctx, state); err != nil {
						println("State send error:", err.Error())
					}
				}
				led.Set(!led.Get())
			}
		}
	}
}

func setupRouter(ctx context.Context) (*dndm.Router, error) {
	// For TinyGo, we need to use the UART directly
	// This is a simplified setup - actual implementation may need adjustments for TinyGo compatibility
	embeddedPeer, err := dndm.PeerFromString("serial:///easyrobot.manipulator")
	if err != nil {
		return nil, err
	}

	// Create container endpoint that can accept endpoints dynamically
	containerEP := dndm.NewContainer("manipulator", 10)

	// Create router with container endpoint
	router, err := dndm.New(
		dndm.WithContext(ctx),
		dndm.WithQueueSize(10),
		dndm.WithEndpoint(containerEP),
	)
	if err != nil {
		return nil, err
	}

	// The host talks over the board's serial port. TinyGo's machine.Serial has no
	// blocking Read (USB CDC returns 0, nil when empty), so dndm's stream gets it
	// through devices.BlockingSerial.
	if err := link.Attach(ctx, embeddedPeer, embeddedPeer, devices.NewBlockingSerial(uart), containerEP); err != nil {
		return nil, err
	}

	return router, nil
}

func handleConfig(config *types.ManipulatorConfig) {
	if config == nil {
		return
	}

	if len(config.Motors) != len(manipulatorConfig) {
		println("Motor count mismatch")
		return
	}

	// The host names pads; this board's table turns them into chip pins. A config that names none is refused whole.
	motors, err := pads.Motors(padTable, config.Motors)
	if err != nil {
		println("Config refused:", err.Error())
		return
	}
	// Configure keeps the PWM channels opened at start (the pins of manipulatorConfig); a config naming other pads would be
	// accepted and not driven, so it is refused.
	for i := range motors {
		if motors[i].Pin != manipulatorConfig[i].Pin {
			println("Config refused: motor", i, "is on pin", motors[i].Pin, "but the firmware drives pin", manipulatorConfig[i].Pin)
			return
		}
	}

	// The host's Motion limits apply per joint; limits the profile cannot take refuse the config before anything changes.
	profiles, err := limits.Profiles(config.Motion, len(motors))
	if err != nil {
		println("Config refused:", err.Error())
		return
	}
	speeds, err := limits.Speeds(config.Motion, len(motors))
	if err != nil {
		println("Config refused:", err.Error())
		return
	}

	motionLock.Lock()
	defer motionLock.Unlock()

	if err := manipulator.Configure(motors); err != nil {
		println("Configure error:", err.Error())
		return
	}

	// Initialize motion controllers; a TIMED move under way ends where the arm is, and later ones keep the new speed limits.
	timedMove.Stop()
	timedSpeed = speeds
	motion = profiles
	for i := range motors {
		motion[i].Input = motors[i].Default
		motion[i].Output = motors[i].Default
		motion[i].Target = motors[i].Default
	}

	// Handle kinematics configuration for planar/dh modes
	handleKinematicsConfig(config)

	println("Motors configured")
}

func handleTarget(target *types.ManipulatorTarget) {
	if target == nil {
		return
	}

	motionLock.Lock()
	defer motionLock.Unlock()

	angles, ok := targetAngles(target)
	if !ok {
		return
	}

	switch target.Mode {
	case types.ManipulatorMode_MANIPULATOR_MODE_TRACK:
		// A TRACK target takes over from a TIMED move: the move's last angle and speed are already in motion, so the profile
		// carries on from them and brakes smoothly.
		timedMove.Stop()
		for i := range motion {
			motion[i].Target = angles[i]
		}
	case types.ManipulatorMode_MANIPULATOR_MODE_TIMED:
		// The move starts from where the joints are now. A refused move changes nothing.
		for i := range motion {
			timedAngle[i] = motion[i].Output
		}
		if err := timedMove.Begin(timedAngle, angles, target.DurationMs, target.Curve, timedSpeed); err != nil {
			println("Timed move refused:", err.Error())
			return
		}
		for i := range motion {
			motion[i].Target = angles[i]
		}
	default:
		// DIRECT is reserved, and an unknown mode is a newer host: neither is guessed at.
		println("Target mode", int32(target.Mode), "is not supported")
	}
}

// targetAngles returns the joint angles in degrees a target asks for, from the end effector through the kinematics in the
// planar and DH builds and from joint_angles in the raw build. A joint the kinematics gives no angle for keeps its target.
func targetAngles(target *types.ManipulatorTarget) ([]float32, bool) {
	angles := make([]float32, len(motion))
	for i := range motion {
		angles[i] = motion[i].Target
	}

	// Check if we have kinematics (planar/dh mode)
	if kinematics != nil {
		// Kinematics mode: use end effector position
		if target.EndEffectorPosition == nil {
			println("End effector position required for kinematics mode")
			return nil, false
		}

		// Calculate joint angles using inverse kinematics
		jointAngles, err := kinematics.Inverse(
			target.EndEffectorPosition.X,
			target.EndEffectorPosition.Y,
			target.EndEffectorPosition.Z,
			target.EndEffectorOrientation,
		)
		if err != nil {
			println("IK error:", err.Error())
			return nil, false
		}

		// Convert from radians to degrees
		for i := range angles {
			if i < len(jointAngles) {
				angles[i] = jointAngles[i] * 180.0 / 3.14159265359
			}
		}
		return angles, true
	}

	// Raw mode: use joint angles directly
	if len(target.JointAngles) != len(manipulatorConfig) {
		println("Target count mismatch")
		return nil, false
	}
	copy(angles, target.JointAngles)
	return angles, true
}

// stepTimed advances a TIMED move by dt seconds and drives the servos. It runs every tick and allocates nothing. The angle
// and speed go into motion too, so a TRACK target that arrives mid-move carries on from them.
func stepTimed(dt float32) {
	motionLock.Lock()
	defer motionLock.Unlock()

	if !timedMove.Active() {
		return
	}
	timedMove.Step(dt, timedAngle, timedSpeeds)
	for i := range motion {
		motion[i].Input = timedAngle[i]
		motion[i].Output = timedAngle[i]
		motion[i].Velocity = timedSpeeds[i]
		motion[i].Acceleration = 0
	}
	manipulator.Set(timedAngle)
}

var now = time.Now()

func updateMotion() *types.ManipulatorState {
	state := make([]float32, len(motion))
	velocities := make([]float32, len(motion))

	motionLock.Lock()
	d := time.Since(now)
	// While a TIMED move runs it owns the servos (stepTimed); the TRACK profile is not updated.
	timedRunning := timedMove.Active()
	for i := range motion {
		if !timedRunning {
			motion[i].Update(float32(d.Seconds()))
		}
		state[i] = motion[i].Output
		velocities[i] = motion[i].Velocity
	}
	if !timedRunning {
		manipulator.Set(state[:len(motion)])
	}
	motionLock.Unlock()

	now = time.Now()

	// Convert to proto state
	jointAngles := make([]float32, len(state))
	jointVelocities := make([]float32, len(velocities))
	copy(jointAngles, state)
	copy(jointVelocities, velocities)

	return &types.ManipulatorState{
		JointAngles:     jointAngles,
		JointVelocities: jointVelocities,
		Timestamp:       time.Now().UnixNano(),
	}
}
