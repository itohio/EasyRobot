package camera

import newcamera "github.com/itohio/EasyRobot/x/devices/camera"

// This package now lives in x/devices/camera. These are the names it has
// always had, kept so that the code that imports the old path builds unchanged
// (except ErrNoDevice, which was ErrNoDriver, and Camera.Device, which was
// Camera.Driver: both renamed in x/devices/camera). The types are aliases and the
// error sentinels are the same values (the same pointers: errors.Is works across
// the two paths); FrameSize is a wrapper. The ESP32-S3 backend is x/devices/camera/esp32s3cam and the OV3660 driver
// x/devices/camera/sensor/ov3660: nothing of either is here. The K210 names are in forward_k210.go.

type (
	Config  = newcamera.Config
	Frame   = newcamera.Frame
	Backend = newcamera.Backend
)

var (
	ErrTimeout    = newcamera.ErrTimeout
	ErrBufSize    = newcamera.ErrBufSize
	ErrBufAlign   = newcamera.ErrBufAlign
	ErrFormat     = newcamera.ErrFormat
	ErrNoDevice   = newcamera.ErrNoDevice
	ErrNoControls = newcamera.ErrNoControls
	ErrOverflow   = newcamera.ErrOverflow
	ErrIncomplete = newcamera.ErrIncomplete
)

// FrameSize is camera.FrameSize.
func FrameSize(cfg Config) int { return newcamera.FrameSize(cfg) }
