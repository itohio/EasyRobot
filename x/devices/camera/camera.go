// Package camera captures images from an SCCB-configured image sensor. The
// API is the same on every host; each host has its own backend
// package (k210dvp: the K210 DVP; esp32s3cam: the ESP32-S3 LCD_CAM, both under
// this directory). A host without a backend has no Identify/Open, so a
// firmware build for it fails at compile time.
//
// # Backend contract
//
// Every backend package defines, with these exact names:
//
//	type Pins struct{ … }                                  // host-specific pin set
//	func Identify(cfg Config, pins Pins) (sensor.ID, error) // power up, read the sensor id, configure nothing
//	func Open(cfg Config, pins Pins) (*Camera, error)       // identify, configure the sensor and the capture path
//	type Camera struct{ … }                                // implements Backend
//	func (c *Camera) Device() sensor.Sensor                 // the sensor device, for sensor-specific settings
//
// and asserts the method set at compile time:
//
//	var _ Backend = (*Camera)(nil)
//
// Shared rules:
//   - Errors: unsupported format or size ErrFormat (also when the sensor
//     driver rejects the mode); buffer too small
//     ErrBufSize; buffer misaligned or in memory the capture engine cannot
//     write ErrBufAlign; no frame in time ErrTimeout; unknown sensor
//     ErrNoDevice; a sensor device without controls ErrNoControls; the capture
//     engine lost data (FIFO overflow/underflow, where the host reports it)
//     ErrOverflow; a JPEG frame without its FF D8 or FF D9 marker, a cut
//     frame, ErrIncomplete.
//   - A failed Open leaves the sensor powered down.
//   - Raw formats (Y8, RGB565, RGB888Planar, YUV422): Capture needs
//     FrameSize(cfg) bytes; RGB565 comes out little-endian, pixels in raster
//     order; RGB888Planar as the R, G and B planes, each W×H in raster order.
//   - JPEG: FrameSize returns 0 because the sensor decides the size. Every
//     backend documents the buffer to pass for a JPEG: the K210 DVP's
//     JPEGBufSize constant; the ESP32-S3's function JPEGBufSize(cfg Config)
//     int, which follows the resolution, at most MaxJPEG, PSRAM for large
//     ones. Frame.Data is truncated to the JPEG's length, from FF D8 to FF D9
//     inclusive. A JPEG larger than the buffer gives ErrBufSize; a cut frame
//     ErrIncomplete.
//   - Frame.Data aliases the caller's buffer (or a host alias of it) and is
//     valid until the next Capture.
//   - Capture does not allocate. The controls and Identify go over SCCB and
//     may allocate where the host's I2C driver does (ESP32-S3: TinyGo 0.43's
//     machine.I2C allocates per transfer).
//   - A backend whose capture engine writes frames by itself may also offer
//     [Overlapped], so that the next frame is captured while the CPU works
//     on the last one (the K210 DVP does).
package camera

import (
	"errors"

	"github.com/itohio/EasyRobot/x/devices/camera/sensor"
)

// Config selects the sensor output and the sensor clock.
type Config struct {
	sensor.Mode
	XCLK uint32 // sensor clock in Hz; 0 = backend default
}

// Frame is one captured image; Data aliases the caller's buffer.
type Frame struct {
	Width, Height uint16
	Format        sensor.Format
	Seq           uint32
	Data          []byte
}

// Backend is the method set every host's Camera implements.
type Backend interface {
	Sensor() sensor.ID
	Capture(buf []byte) (Frame, error)
	SetControls(sensor.Controls) error
	ReadControls() (sensor.Controls, error)
	Close() error
}

var (
	// ErrTimeout: the frame did not complete (or no VSYNC arrived) before the backend deadline.
	ErrTimeout = errors.New("camera: timeout")
	// ErrBufSize: the buffer is smaller than the frame needs.
	ErrBufSize = errors.New("camera: buffer too small for the frame")
	// ErrBufAlign: the buffer is misaligned or in memory the capture engine cannot write.
	ErrBufAlign = errors.New("camera: buffer misaligned, or in memory this host's capture engine cannot write")
	// ErrFormat: the requested format or size is not supported by this backend.
	ErrFormat = errors.New("camera: format or size not supported by this backend")
	// ErrNoDevice: the backend has no device for this sensor.
	ErrNoDevice = errors.New("camera: no device for this sensor")
	// ErrNoControls: the sensor device has no exposure, gain or white-balance controls.
	ErrNoControls = errors.New("camera: sensor device has no exposure/gain/white-balance controls")
	// ErrOverflow: the capture FIFO overflowed or underflowed, so frame data was lost.
	ErrOverflow = errors.New("camera: capture FIFO overflowed or underflowed; frame data lost")
	// ErrBusy: a capture started earlier is still pending.
	ErrBusy = errors.New("camera: a started capture is still pending")
	// ErrNotStarted: no capture was started, so there is nothing to wait for.
	ErrNotStarted = errors.New("camera: no capture was started")

	// ErrIncomplete is returned by Capture for a JPEG frame without its start
	// (FF D8) or end (FF D9) marker. It is the shared contract of every backend.
	ErrIncomplete = errors.New("camera: incomplete JPEG frame")
)

// Overlapped is the split capture a backend may offer besides Capture: Start
// arms the capture of the next whole frame into buf and returns at once, the
// capture engine then writes the frame by itself while the CPU does other
// work, and Wait returns the frame (immediately if it is already complete).
// Start needs the buffer a Capture of the same format would. buf belongs to
// the capture engine from Start until Wait returns, and the frame is the
// next one that starts after Start, not an older one. At most one capture is
// pending: Start while one is returns ErrBusy, Wait without a Start
// ErrNotStarted, and Capture while one is pending ErrBusy. Wait returns
// ErrTimeout if the frame does not complete within a second, and the capture
// is then abandoned. Reconfigure and Close abandon a pending capture too. The
// engine does not write buf after Wait returns (with a frame or an error),
// or after Reconfigure or Close: the caller may reuse or drop it. If the
// sensor stopped mid-frame, the engine is still busy with that frame until the
// sensor resumes, and Start and Capture return ErrTimeout until it has
// finished. Neither method allocates.
type Overlapped interface {
	Start(buf []byte) error
	Wait() (Frame, error)
}

// FrameSize is the buffer size Capture needs for cfg. It is 0 for JPEG
// (whose size the sensor decides), for unknown formats, and for sizes that
// do not fit an int (32-bit hosts).
func FrameSize(cfg Config) int {
	px := uint64(cfg.W) * uint64(cfg.H)
	var n uint64
	switch cfg.Format {
	case sensor.Y8:
		n = px
	case sensor.RGB565, sensor.YUV422:
		n = 2 * px
	case sensor.RGB888Planar:
		n = 3 * px
	default:
		return 0
	}
	if n > uint64(maxInt) {
		return 0
	}
	return int(n)
}

const maxInt = int(^uint(0) >> 1)
