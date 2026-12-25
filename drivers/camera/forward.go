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
	// Config is x/devices/camera.Config, the sensor output mode (embedded sensor.Mode) and the sensor clock XCLK in Hz, 0
	// for the backend default.
	Config = newcamera.Config
	// Frame is x/devices/camera.Frame, one captured image: width, height, format, sequence number and Data, which aliases
	// the caller's buffer.
	Frame = newcamera.Frame
	// Backend is x/devices/camera.Backend, the method set every host's Camera implements: Sensor, Capture, SetControls,
	// ReadControls and Close.
	Backend = newcamera.Backend
)

var (
	// ErrTimeout is x/devices/camera.ErrTimeout, returned when the frame did not complete, or no VSYNC arrived, before the
	// backend's deadline.
	ErrTimeout = newcamera.ErrTimeout
	// ErrBufSize is x/devices/camera.ErrBufSize, returned when the buffer is smaller than the frame needs, or a JPEG is
	// larger than the buffer.
	ErrBufSize = newcamera.ErrBufSize
	// ErrBufAlign is x/devices/camera.ErrBufAlign, returned when the buffer is misaligned or in memory the capture engine
	// cannot write.
	ErrBufAlign = newcamera.ErrBufAlign
	// ErrFormat is x/devices/camera.ErrFormat, returned for a format or size the backend does not support.
	ErrFormat = newcamera.ErrFormat
	// ErrNoDevice is x/devices/camera.ErrNoDevice, returned when the backend has no device for the sensor. It was
	// ErrNoDriver in this package before the move.
	ErrNoDevice = newcamera.ErrNoDevice
	// ErrNoControls is x/devices/camera.ErrNoControls, returned when the sensor device has no exposure, gain or
	// white-balance controls.
	ErrNoControls = newcamera.ErrNoControls
	// ErrOverflow is x/devices/camera.ErrOverflow, returned when the capture FIFO overflowed or underflowed and frame data
	// was lost.
	ErrOverflow = newcamera.ErrOverflow
	// ErrIncomplete is x/devices/camera.ErrIncomplete, returned by Capture for a JPEG frame without its FF D8 start or FF
	// D9 end marker.
	ErrIncomplete = newcamera.ErrIncomplete
)

// FrameSize is camera.FrameSize.
func FrameSize(cfg Config) int { return newcamera.FrameSize(cfg) }
