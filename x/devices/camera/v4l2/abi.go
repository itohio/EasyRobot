// Package v4l2 reads MJPEG frames from a Linux V4L2 capture device (a USB capture board, a webcam) in pure Go
// (golang.org/x/sys/unix, no cgo, no ffmpeg, no other module): it negotiates MJPEG (or JPEG), maps the driver's
// buffers and hands each dequeued JPEG, unaltered, to a Sink. It decodes and transcodes nothing: a board that
// offers neither format is refused, naming what it lists.
//
// The reader runs on Linux only (Capture on any other host returns an error wrapping ErrUnavailable and
// devices.ErrNotSupported) and supports 64-bit Linux only: on a 32-bit build, as on a 32-bit Raspberry Pi OS,
// Capture returns an error wrapping ErrUnavailable. Tests use an in-memory driver behind the unexported
// kernel interface, so no camera is needed; the ABI test checks the struct layouts and ioctl numbers where the
// code runs.
//
// The struct layouts and ioctl numbers below are those of the
// 64-bit kernel ABI (linux/videodev2.h on linux/arm64 and linux/amd64); the
// ABI test checks them where the code runs.
package v4l2

import "unsafe"

// Buffer types, memory kinds, capability and buffer flags used here.
const (
	bufTypeVideoCapture = 1
	memoryMMAP          = 1
	fieldAny            = 0

	capVideoCapture = 0x00000001
	capStreaming    = 0x04000000
	capDeviceCaps   = 0x80000000

	bufFlagError = 0x00000040

	frmSizeDiscrete   = 1
	frmSizeContinuous = 3 // stepwise is 2

	frmIvalDiscrete = 1
)

// fourcc packs four bytes the way V4L2 names a pixel format.
func fourcc(a, b, c, d byte) uint32 {
	return uint32(a) | uint32(b)<<8 | uint32(c)<<16 | uint32(d)<<24
}

var (
	pixMJPEG = fourcc('M', 'J', 'P', 'G')
	pixJPEG  = fourcc('J', 'P', 'E', 'G')
)

// capability is struct v4l2_capability.
type capability struct {
	Driver       [16]byte
	Card         [32]byte
	BusInfo      [32]byte
	Version      uint32
	Capabilities uint32
	DeviceCaps   uint32
	Reserved     [3]uint32
}

// fmtDesc is struct v4l2_fmtdesc.
type fmtDesc struct {
	Index       uint32
	Type        uint32
	Flags       uint32
	Description [32]byte
	PixelFormat uint32
	MbusCode    uint32
	Reserved    [3]uint32
}

// pixFormat is struct v4l2_pix_format.
type pixFormat struct {
	Width        uint32
	Height       uint32
	PixelFormat  uint32
	Field        uint32
	BytesPerLine uint32
	SizeImage    uint32
	Colorspace   uint32
	Priv         uint32
	Flags        uint32
	YcbcrEnc     uint32
	Quantization uint32
	XferFunc     uint32
}

// format is struct v4l2_format: the type, then a 200-byte union that holds
// pointers (v4l2_window), so on LP64 it starts at offset 8 and the struct is 208
// bytes (204 on 32-bit ARM; this package supports 64-bit only).
type format struct {
	Type uint32
	_    [4]byte
	Pix  pixFormat
	_    [152]byte
}

// requestBuffers is struct v4l2_requestbuffers.
type requestBuffers struct {
	Count        uint32
	Type         uint32
	Memory       uint32
	Capabilities uint32
	Flags        uint8
	Reserved     [3]uint8
}

type timeval struct {
	Sec  int64
	Usec int64
}

type timecode struct {
	Type     uint32
	Flags    uint32
	Frames   uint8
	Seconds  uint8
	Minutes  uint8
	Hours    uint8
	Userbits [4]uint8
}

// buffer is struct v4l2_buffer on LP64: M is the union (the mmap offset in its
// low 32 bits for V4L2_MEMORY_MMAP).
type buffer struct {
	Index     uint32
	Type      uint32
	BytesUsed uint32
	Flags     uint32
	Field     uint32
	Timestamp timeval
	Timecode  timecode
	Sequence  uint32
	Memory    uint32
	M         uint64
	Length    uint32
	Reserved2 uint32
	RequestFD int32
}

type fract struct{ Num, Den uint32 }

// captureParm is struct v4l2_captureparm.
type captureParm struct {
	Capability   uint32
	CaptureMode  uint32
	TimePerFrame fract
	ExtendedMode uint32
	ReadBuffers  uint32
	Reserved     [4]uint32
}

// streamParm is struct v4l2_streamparm: the type, then a 200-byte union.
type streamParm struct {
	Type    uint32
	Capture captureParm
	_       [160]byte
}

// frmSizeEnum is struct v4l2_frmsizeenum; Union is the discrete {width, height}
// or the stepwise {minW, maxW, stepW, minH, maxH, stepH}.
type frmSizeEnum struct {
	Index       uint32
	PixelFormat uint32
	Type        uint32
	Union       [6]uint32
	Reserved    [2]uint32
}

// frmIvalEnum is struct v4l2_frmivalenum; Union is the discrete {num, den} or the
// stepwise {min, max, step} fractions.
type frmIvalEnum struct {
	Index       uint32
	PixelFormat uint32
	Width       uint32
	Height      uint32
	Type        uint32
	Union       [6]uint32
	Reserved    [2]uint32
}

// ioc encodes an ioctl number (asm-generic: dir<<30 | size<<16 | type<<8 | nr).
func ioc(dir, nr, size uintptr) uintptr { return dir<<30 | size<<16 | 'V'<<8 | nr }

const (
	iocWrite = 1
	iocRead  = 2
)

var (
	vidiocQuerycap         = ioc(iocRead, 0, unsafe.Sizeof(capability{}))
	vidiocEnumFmt          = ioc(iocRead|iocWrite, 2, unsafe.Sizeof(fmtDesc{}))
	vidiocSFmt             = ioc(iocRead|iocWrite, 5, unsafe.Sizeof(format{}))
	vidiocReqbufs          = ioc(iocRead|iocWrite, 8, unsafe.Sizeof(requestBuffers{}))
	vidiocQuerybuf         = ioc(iocRead|iocWrite, 9, unsafe.Sizeof(buffer{}))
	vidiocQbuf             = ioc(iocRead|iocWrite, 15, unsafe.Sizeof(buffer{}))
	vidiocDqbuf            = ioc(iocRead|iocWrite, 17, unsafe.Sizeof(buffer{}))
	vidiocStreamon         = ioc(iocWrite, 18, unsafe.Sizeof(int32(0)))
	vidiocStreamoff        = ioc(iocWrite, 19, unsafe.Sizeof(int32(0)))
	vidiocSParm            = ioc(iocRead|iocWrite, 22, unsafe.Sizeof(streamParm{}))
	vidiocEnumFramesizes   = ioc(iocRead|iocWrite, 74, unsafe.Sizeof(frmSizeEnum{}))
	vidiocEnumFrameintervs = ioc(iocRead|iocWrite, 75, unsafe.Sizeof(frmIvalEnum{}))
)
