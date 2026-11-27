//go:build k210

package camera

import (
	newcamera "github.com/itohio/EasyRobot/x/devices/camera"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
)

// The K210 backend's names, as forward.go keeps the portable ones: aliases for
// the types, a constant, and wrappers for the three functions.

type (
	Pins   = newcamera.Pins
	Clocks = newcamera.Clocks
	Camera = newcamera.Camera
)

const JPEGBufSize = newcamera.JPEGBufSize

// ClockInfo is camera.ClockInfo.
func ClockInfo() Clocks { return newcamera.ClockInfo() }

// Identify is camera.Identify.
func Identify(cfg Config, pins Pins) (sensor.ID, error) { return newcamera.Identify(cfg, pins) }

// Open is camera.Open.
func Open(cfg Config, pins Pins) (*Camera, error) { return newcamera.Open(cfg, pins) }
