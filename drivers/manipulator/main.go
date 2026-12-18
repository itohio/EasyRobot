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
	"errors"
	"machine"
	"time"

	"github.com/itohio/dndm/edge"

	"github.com/itohio/EasyRobot/drivers/manipulator/arm"
	"github.com/itohio/EasyRobot/drivers/manipulator/link"
	"github.com/itohio/EasyRobot/drivers/manipulator/timed"
	types "github.com/itohio/EasyRobot/types/control"
	"github.com/itohio/EasyRobot/x/devices"
	"github.com/itohio/EasyRobot/x/devices/servo"
	"github.com/itohio/EasyRobot/x/devices/xiao"
)

// armPeer is the arm's name on the dndm link.
const armPeer = "easyrobot.manipulator"

// manipulatorConfig is the three servos the firmware opens at start, on pads D8, D9 and D10.
var manipulatorConfig = []servo.Motor{
	servo.NewMotorConfig(servo.WithPin(uint32(machine.D8))),
	servo.NewMotorConfig(servo.WithPin(uint32(machine.D9))),
	servo.NewMotorConfig(servo.WithPin(uint32(machine.D10))),
}

// theArm is the arm's control; main creates it.
var theArm *arm.Arm

// getIntentPath returns the DNDM intent path based on build tags
func getIntentPath() string {
	// Build tags determine the mode:
	// - planar tag: planar mode
	// - dh tag: DH mode
	// - neither: raw mode
	// This is evaluated at compile time, so each build will have the correct path
	return getIntentPathImpl()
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

	// Create PWM device for servos and the servo array on the arm's three pins
	servos, err := servo.NewServoArray(xiao.NewPWMDevice(), manipulatorConfig)
	if err != nil {
		println("Failed to create servo array:", err.Error())
		return
	}
	theArm, err = arm.New(padTable, servos, manipulatorConfig)
	if err != nil {
		println("Failed to create the arm:", err.Error())
		return
	}

	ctx := context.Background()

	// Declare intent based on build mode
	intentPath := getIntentPath()
	println("Manipulator mode:", intentPath)

	// The host talks over the board's serial port. TinyGo's machine.Serial has no blocking Read (USB CDC returns 0, nil
	// when empty), so dndm's stream gets it through devices.BlockingSerial. The arm is a dndm edge: no Router and no
	// Container, one state route out and a config and a target route in.
	conn, err := link.Open(devices.NewBlockingSerial(uart), armPeer, intentPath)
	if err != nil {
		println("Failed to open the dndm link:", err.Error())
		return
	}
	defer conn.Node.Close()

	println("Manipulator initialized with intent:", intentPath)

	// The control loop runs at 50 Hz.
	ticker := time.NewTicker(timed.TimedPeriod)
	defer ticker.Stop()

	dropped, err := conn.Serve(ctx, ticker.C, &armLoop{state: conn.State, led: led, last: time.Now(), lastTrack: time.Now()})
	// The same safe state as every other failure here: main returns, the servos keep their last pulse and the LED blinks.
	println("The dndm link ended:", err.Error(), "dropped messages:", dropped)
}

// armLoop is what the arm does with what the link delivers: config and target go to the arm and every tick is a control
// step.
type armLoop struct {
	state     *edge.Out[*types.ManipulatorState]
	led       machine.Pin
	last      time.Time
	lastTrack time.Time
	clock     timed.Clock
}

func (l *armLoop) Config(c *types.ManipulatorConfig) {
	if err := theArm.Config(c); err != nil {
		println("Config refused:", err.Error())
		return
	}
	// Handle kinematics configuration for planar/dh modes
	handleKinematicsConfig(theArm, c)
	println("Motors configured")
}

func (l *armLoop) Target(t *types.ManipulatorTarget) {
	if err := theArm.Target(t); err != nil {
		println("Target refused:", err.Error())
	}
}

// Tick is the 50 Hz step: a TIMED move steps on every tick; TRACK and the state message run on every fifth, 10 Hz as before.
func (l *armLoop) Tick() {
	t := time.Now()
	if err := theArm.Tick(t.Sub(l.last)); err != nil {
		println("Servo error:", err.Error())
	}
	l.last = t
	if !l.clock.Tick() {
		return
	}
	state, err := theArm.Track(t.Sub(l.lastTrack))
	l.lastTrack = t
	if err != nil {
		println("Servo error:", err.Error())
	}
	// Before the host subscribes there is nobody to send to: the state is dropped, not reported.
	if err := l.state.Send(state); err != nil && !errors.Is(err, edge.ErrNoInterest) {
		println("State send error:", err.Error())
	}
	l.led.Set(!l.led.Get())
}
