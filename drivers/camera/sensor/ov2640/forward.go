package ov2640

import newov2640 "github.com/itohio/EasyRobot/x/devices/camera/sensor/ov2640"

// This package now lives in x/devices/camera/sensor/ov2640. These are the names
// it has always had, kept so that the code that imports the old path builds
// unchanged; the types and the error sentinels are the same types and values, and the one
// constant and LineNS are the same.

type (
	Options = newov2640.Options
	Sensor  = newov2640.Sensor
)

const (
	Addr = newov2640.Addr
)

var (
	ErrNoLineTime = newov2640.ErrNoLineTime
	ErrMode       = newov2640.ErrMode
)

// LineNS is ov2640.LineNS.
func LineNS(xclkHz uint32) uint32 { return newov2640.LineNS(xclkHz) }
