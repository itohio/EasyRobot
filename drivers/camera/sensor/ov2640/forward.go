package ov2640

import newov2640 "github.com/itohio/EasyRobot/x/devices/camera/sensor/ov2640"

// This package now lives in x/devices/camera/sensor/ov2640. These are the names
// it has always had, kept so that the code that imports the old path builds
// unchanged; the types and the error sentinels are the same types and values, and the one
// constant and LineNS are the same.

type (
	// Options is x/devices/camera/sensor/ov2640.Options, the host-specific choices for the sensor: clock doubling and
	// divider, YUV byte order, JPEG HREF timing and the line period LineNS.
	Options = newov2640.Options
	// Sensor is x/devices/camera/sensor/ov2640.Sensor, the OV2640 driver: a sensor.Bus and Options, with Init, Name,
	// SetControls, ReadControls and SetQuality.
	Sensor = newov2640.Sensor
)

const (
	// Addr is x/devices/camera/sensor/ov2640.Addr, the OV2640's 7-bit SCCB address, 0x30.
	Addr = newov2640.Addr
)

var (
	// ErrNoLineTime is x/devices/camera/sensor/ov2640.ErrNoLineTime, returned when the line period of the current mode is
	// unknown (Options.LineNS is 0, or the mode is SVGA, UXGA or JPEG), so exposure cannot be converted.
	ErrNoLineTime = newov2640.ErrNoLineTime
	// ErrMode is x/devices/camera/sensor/ov2640.ErrMode, returned for a size or format the device does not set up.
	ErrMode = newov2640.ErrMode
)

// LineNS is ov2640.LineNS.
func LineNS(xclkHz uint32) uint32 { return newov2640.LineNS(xclkHz) }
