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
	// Pins is x/devices/camera/k210dvp.Pins, the K210 FPIOA pins of the camera's control signals: SDA and SCL for SCCB,
	// RST, PWDN and XCLK driven by the DVP, VSYNC, HREF and PCLK from the sensor. Built with the k210 tag only.
	Pins = k210dvp.Pins
	// Clocks is x/devices/camera/k210dvp.Clocks, the K210 clock rates the DVP runs from (PLL0, ACLK, APB1, XCLK, SCCB),
	// for diagnostics. Built with the k210 tag only.
	Clocks = k210dvp.Clocks
	// Camera is x/devices/camera/k210dvp.Camera, an opened K210 DVP camera; it implements Backend and Overlapped. Built
	// with the k210 tag only.
	Camera = k210dvp.Camera
)

// JPEGBufSize is x/devices/camera/k210dvp.JPEGBufSize, the buffer a JPEG capture needs: 256 bytes for each of at most
// 1023 DVP lines. Built with the k210 tag only.
const JPEGBufSize = k210dvp.JPEGBufSize

// ClockInfo is k210dvp.ClockInfo.
func ClockInfo() Clocks { return k210dvp.ClockInfo() }

// Identify is k210dvp.Identify.
func Identify(cfg Config, pins Pins) (sensor.ID, error) { return k210dvp.Identify(cfg, pins) }

// Open is k210dvp.Open.
func Open(cfg Config, pins Pins) (*Camera, error) { return k210dvp.Open(cfg, pins) }
