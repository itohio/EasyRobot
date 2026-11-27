//go:build k210

package camera

import (
	"github.com/itohio/EasyRobot/x/devices/camera/k210dvp"
	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
)

// The K210 backend's names, as forward.go keeps the portable ones. The K210
// backend now lives in x/devices/camera/k210dvp: aliases for the types, a
// constant, and wrappers for the three functions.

type (
	Pins   = k210dvp.Pins
	Clocks = k210dvp.Clocks
	Camera = k210dvp.Camera
)

const JPEGBufSize = k210dvp.JPEGBufSize

// ClockInfo is k210dvp.ClockInfo.
func ClockInfo() Clocks { return k210dvp.ClockInfo() }

// Identify is k210dvp.Identify.
func Identify(cfg Config, pins Pins) (sensor.ID, error) { return k210dvp.Identify(cfg, pins) }

// Open is k210dvp.Open.
func Open(cfg Config, pins Pins) (*Camera, error) { return k210dvp.Open(cfg, pins) }
