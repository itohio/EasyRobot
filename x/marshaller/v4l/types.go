//go:build linux

package v4l

import (
	"context"
	"fmt"

	"github.com/itohio/EasyRobot/x/marshaller/types"
	"github.com/itohio/EasyRobot/x/math/tensor"
)

// CameraDevice implements the shared CameraDevice interface
type CameraDevice interface {
	// Info returns device information and capabilities
	Info() types.CameraInfo

	// Open opens the device with specified options
	Open(opts ...types.CameraOption) (types.CameraStream, error)

	// Close closes the device
	Close() error
}

// CameraStream implements the shared CameraStream interface
type CameraStream interface {
	// Start begins frame capture
	Start(ctx context.Context) error

	// Stop halts frame capture
	Stop() error

	// Controller returns the camera controller for runtime control
	Controller() types.CameraController

	// Close closes the stream
	Close() error
}

// CameraController implements the shared CameraController interface
type CameraController interface {
	// Controls returns available device controls
	Controls() []types.ControlInfo

	// SetControl sets a device control value by name
	SetControl(name string, value int32) error

	// GetControl gets a device control value by name
	GetControl(name string) (int32, error)

	// GetControls gets all control values
	GetControls() (map[string]int32, error)

	// SetControls sets multiple control values
	SetControls(controls map[string]int32) error
}

// Frame represents a captured video frame
type Frame struct {
	// Index is the frame sequence number
	Index int

	// Timestamp is capture timestamp (nanoseconds since epoch)
	Timestamp int64

	// Tensor contains the frame data as uint8 tensor (single camera)
	Tensor tensor.Tensor

	// Tensors contains multiple tensors (for synchronized multi-camera frames)
	Tensors []tensor.Tensor

	// Metadata contains frame-specific information
	Metadata map[string]any
}

// CapabilityFlags represents device capabilities
type CapabilityFlags uint32

const (
	// CapVideoCapture is the CapabilityFlags bit 1<<0, named after V4L2_CAP_VIDEO_CAPTURE: single-planar video capture.
	// The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's
	// V4L2_CAP_* values.
	CapVideoCapture CapabilityFlags = 1 << iota
	// CapVideoOutput is the CapabilityFlags bit 1<<1, named after V4L2_CAP_VIDEO_OUTPUT: single-planar video output. The
	// bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's
	// V4L2_CAP_* values.
	CapVideoOutput
	// CapVideoOverlay is the CapabilityFlags bit 1<<2, named after V4L2_CAP_VIDEO_OVERLAY: video overlay. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapVideoOverlay
	// CapVBI_CAPTURE is the CapabilityFlags bit 1<<3, named after V4L2_CAP_VBI_CAPTURE: raw VBI capture. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapVBI_CAPTURE
	// CapVBI_OUTPUT is the CapabilityFlags bit 1<<4, named after V4L2_CAP_VBI_OUTPUT: raw VBI output. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapVBI_OUTPUT
	// CapSLICED_VBI_CAPTURE is the CapabilityFlags bit 1<<5, named after V4L2_CAP_SLICED_VBI_CAPTURE: sliced VBI capture.
	// The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's
	// V4L2_CAP_* values.
	CapSLICED_VBI_CAPTURE
	// CapSLICED_VBI_OUTPUT is the CapabilityFlags bit 1<<6, named after V4L2_CAP_SLICED_VBI_OUTPUT: sliced VBI output. The
	// bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's
	// V4L2_CAP_* values.
	CapSLICED_VBI_OUTPUT
	// CapRDS_CAPTURE is the CapabilityFlags bit 1<<7, named after V4L2_CAP_RDS_CAPTURE: RDS data capture. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapRDS_CAPTURE
	// CapVideoOutputOverlay is the CapabilityFlags bit 1<<8, named after V4L2_CAP_VIDEO_OUTPUT_OVERLAY: video output
	// overlay. The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the
	// kernel's V4L2_CAP_* values.
	CapVideoOutputOverlay
	// CapHW_FREQ_SEEK is the CapabilityFlags bit 1<<9, named after V4L2_CAP_HW_FREQ_SEEK: hardware frequency seek. The
	// bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's
	// V4L2_CAP_* values.
	CapHW_FREQ_SEEK
	// CapRDS_OUTPUT is the CapabilityFlags bit 1<<10, named after V4L2_CAP_RDS_OUTPUT: RDS data output. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapRDS_OUTPUT
	// CapVideoCaptureMplane is the CapabilityFlags bit 1<<11, named after V4L2_CAP_VIDEO_CAPTURE_MPLANE: multi-planar
	// video capture. The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to
	// equal the kernel's V4L2_CAP_* values.
	CapVideoCaptureMplane
	// CapVideoOutputMplane is the CapabilityFlags bit 1<<12, named after V4L2_CAP_VIDEO_OUTPUT_MPLANE: multi-planar video
	// output. The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the
	// kernel's V4L2_CAP_* values.
	CapVideoOutputMplane
	// CapVideoM2M is the CapabilityFlags bit 1<<13, named after V4L2_CAP_VIDEO_M2M: single-planar memory-to-memory. The
	// bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's
	// V4L2_CAP_* values.
	CapVideoM2M
	// CapVideoM2MMplane is the CapabilityFlags bit 1<<14, named after V4L2_CAP_VIDEO_M2M_MPLANE: multi-planar
	// memory-to-memory. The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to
	// equal the kernel's V4L2_CAP_* values.
	CapVideoM2MMplane
	// CapTuner is the CapabilityFlags bit 1<<15, named after V4L2_CAP_TUNER: has a tuner. The bits are numbered here in
	// declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_* values.
	CapTuner
	// CapAudio is the CapabilityFlags bit 1<<16, named after V4L2_CAP_AUDIO: has audio inputs or outputs. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapAudio
	// CapRadio is the CapabilityFlags bit 1<<17, named after V4L2_CAP_RADIO: a radio device. The bits are numbered here in
	// declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_* values.
	CapRadio
	// CapModulator is the CapabilityFlags bit 1<<18, named after V4L2_CAP_MODULATOR: has a modulator. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapModulator
	// CapReadWrite is the CapabilityFlags bit 1<<19, named after V4L2_CAP_READWRITE: read() and write() I/O. The bits are
	// numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_*
	// values.
	CapReadWrite
	// CapAsyncIO is the CapabilityFlags bit 1<<20, named after V4L2_CAP_ASYNCIO: asynchronous I/O. The bits are numbered
	// here in declaration order, consecutively from bit 0, and are not claimed to equal the kernel's V4L2_CAP_* values.
	CapAsyncIO
	// CapStreaming is the CapabilityFlags bit 1<<21, named after V4L2_CAP_STREAMING: streaming I/O (mmap or user
	// pointers). The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal
	// the kernel's V4L2_CAP_* values.
	CapStreaming
	// CapDeviceCaps is the CapabilityFlags bit 1<<22, named after V4L2_CAP_DEVICE_CAPS: the per-node device_caps word is
	// valid. The bits are numbered here in declaration order, consecutively from bit 0, and are not claimed to equal the
	// kernel's V4L2_CAP_* values.
	CapDeviceCaps
)

// V4L-specific constants for internal use
const (
	// Common pixel formats (for internal mapping)
	PixelFmtRGB24   PixelFormat = 'R' | 'G'<<8 | 'B'<<16 | '3'<<24 // RGB24
	PixelFmtBGR24   PixelFormat = 'B' | 'G'<<8 | 'R'<<16 | '3'<<24 // BGR24
	PixelFmtYUYV    PixelFormat = 'Y' | 'U'<<8 | 'Y'<<16 | 'V'<<24 // YUYV
	PixelFmtUYVY    PixelFormat = 'U' | 'Y'<<8 | 'V'<<16 | 'Y'<<24 // UYVY
	PixelFmtYUV420  PixelFormat = 'Y' | 'U'<<8 | '1'<<16 | '2'<<24 // YU12
	PixelFmtYUV422P PixelFormat = '4' | '2'<<8 | '2'<<16 | 'P'<<24 // 422P
	PixelFmtMJPEG   PixelFormat = 'M' | 'J'<<8 | 'P'<<16 | 'G'<<24 // MJPEG
	PixelFmtH264    PixelFormat = 'H' | '2'<<8 | '6'<<16 | '4'<<24 // H264
	PixelFmtNV12    PixelFormat = 'N' | 'V'<<8 | '1'<<16 | '2'<<24 // NV12
	PixelFmtGREY    PixelFormat = 'G' | 'R'<<8 | 'E'<<16 | 'Y'<<24 // GREY
)

// Format describes video stream format (internal V4L-specific)
type Format struct {
	// Width in pixels
	Width int

	// Height in pixels
	Height int

	// PixelFormat is the fourcc pixel format
	PixelFormat PixelFormat

	// FrameRate is frames per second
	FrameRate Fraction

	// Field order (interlaced/progressive)
	Field Field
}

// Fraction represents a fractional value
type Fraction struct {
	Numerator   int
	Denominator int
}

// Field represents interlacing field order
type Field int

const (
	// FieldAny is the Field value 0, named after V4L2_FIELD_ANY: the driver picks the field order; the stream and device
	// code convert the go4vl field type to Field unchanged.
	FieldAny Field = iota
	// FieldNone is the Field value 1, named after V4L2_FIELD_NONE: progressive, not interlaced; the stream and device code
	// convert the go4vl field type to Field unchanged.
	FieldNone
	// FieldTop is the Field value 2, named after V4L2_FIELD_TOP: only the top field; the stream and device code convert
	// the go4vl field type to Field unchanged.
	FieldTop
	// FieldBottom is the Field value 3, named after V4L2_FIELD_BOTTOM: only the bottom field; the stream and device code
	// convert the go4vl field type to Field unchanged.
	FieldBottom
	// FieldInterlaced is the Field value 4, named after V4L2_FIELD_INTERLACED: both fields interleaved, the order set by
	// the video standard; the stream and device code convert the go4vl field type to Field unchanged.
	FieldInterlaced
	// FieldSeqTB is the Field value 5, named after V4L2_FIELD_SEQ_TB: both fields one after the other in a buffer, top
	// first; the stream and device code convert the go4vl field type to Field unchanged.
	FieldSeqTB
	// FieldSeqBT is the Field value 6, named after V4L2_FIELD_SEQ_BT: both fields one after the other in a buffer, bottom
	// first; the stream and device code convert the go4vl field type to Field unchanged.
	FieldSeqBT
	// FieldAlternate is the Field value 7, named after V4L2_FIELD_ALTERNATE: the fields alternate, one per buffer; the
	// stream and device code convert the go4vl field type to Field unchanged.
	FieldAlternate
	// FieldInterlacedTB is the Field value 8, named after V4L2_FIELD_INTERLACED_TB: interleaved, the top field first in
	// time; the stream and device code convert the go4vl field type to Field unchanged.
	FieldInterlacedTB
	// FieldInterlacedBT is the Field value 9, named after V4L2_FIELD_INTERLACED_BT: interleaved, the bottom field first in
	// time; the stream and device code convert the go4vl field type to Field unchanged.
	FieldInterlacedBT
)

// PixelFormat represents V4L2 pixel formats
type PixelFormat uint32

// ToVideoFormat converts the internal Format to the shared VideoFormat.
func (f Format) ToVideoFormat() types.VideoFormat {
	desc := pixelFormatDescription(f.PixelFormat)
	return types.VideoFormat{
		PixelFormat: f.PixelFormat,
		Description: desc,
		Width:       f.Width,
		Height:      f.Height,
		Metadata: map[string]any{
			"frame_rate": f.FrameRate,
			"field":      f.Field,
		},
	}
}

// Common pixel formats
const (
	PixelFmtRGB24   PixelFormat = 'R' | 'G'<<8 | 'B'<<16 | '3'<<24 // RGB24
	PixelFmtBGR24   PixelFormat = 'B' | 'G'<<8 | 'R'<<16 | '3'<<24 // BGR24
	PixelFmtYUYV    PixelFormat = 'Y' | 'U'<<8 | 'Y'<<16 | 'V'<<24 // YUYV
	PixelFmtUYVY    PixelFormat = 'U' | 'Y'<<8 | 'V'<<16 | 'Y'<<24 // UYVY
	PixelFmtYUV420  PixelFormat = 'Y' | 'U'<<8 | '1'<<16 | '2'<<24 // YU12
	PixelFmtYUV422P PixelFormat = '4' | '2'<<8 | '2'<<16 | 'P'<<24 // 422P
	PixelFmtMJPEG   PixelFormat = 'M' | 'J'<<8 | 'P'<<16 | 'G'<<24 // MJPEG
	PixelFmtH264    PixelFormat = 'H' | '2'<<8 | '6'<<16 | '4'<<24 // H264
	PixelFmtNV12    PixelFormat = 'N' | 'V'<<8 | '1'<<16 | '2'<<24 // NV12
	PixelFmtGREY    PixelFormat = 'G' | 'R'<<8 | 'E'<<16 | 'Y'<<24 // GREY
)

// ControlID represents V4L2 control identifiers
type ControlID uint32

// Common control IDs (internal mapping)
const (
	CtrlBrightness ControlID = iota
	CtrlContrast
	CtrlSaturation
	CtrlHue
	CtrlAutoWhiteBalance
	CtrlDoWhiteBalance
	CtrlRedBalance
	CtrlBlueBalance
	CtrlGamma
	CtrlExposure
	CtrlAutogain
	CtrlGain
	CtrlHFlip
	CtrlVFlip
	CtrlPowerLineFrequency
	CtrlHueAuto
	CtrlWhiteBalanceTemperature
	CtrlSharpness
	CtrlBacklightCompensation
	CtrlChromaAGC
	CtrlColorKiller
	CtrlColorEffects
	CtrlAutobrightness
	CtrlBandStopFilter
	CtrlRot
	CtrlBgColor
	CtrlChromaGain
	CtrlIlluminator1
	CtrlIlluminator2
)

// ControlType represents the type of control (internal mapping)
type ControlType int

const (
	// CtrlTypeInteger is the ControlType value 0, named after V4L2_CTRL_TYPE_INTEGER: an integer control;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeInteger ControlType = iota
	// CtrlTypeBoolean is the ControlType value 1, named after V4L2_CTRL_TYPE_BOOLEAN: a boolean control;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeBoolean
	// CtrlTypeMenu is the ControlType value 2, named after V4L2_CTRL_TYPE_MENU: a menu of named choices;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeMenu
	// CtrlTypeButton is the ControlType value 3, named after V4L2_CTRL_TYPE_BUTTON: a button that triggers an action;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeButton
	// CtrlTypeInteger64 is the ControlType value 4, named after V4L2_CTRL_TYPE_INTEGER64: a 64-bit integer control;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeInteger64
	// CtrlTypeCtrlClass is the ControlType value 5, named after V4L2_CTRL_TYPE_CTRL_CLASS: a control class header;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeCtrlClass
	// CtrlTypeString is the ControlType value 6, named after V4L2_CTRL_TYPE_STRING: a string control; controlTypeToString
	// maps it to a name in the shared control info. The values are numbered from 0 here, and device.go and stream.go
	// convert the go4vl control type to ControlType unchanged.
	CtrlTypeString
	// CtrlTypeBitmask is the ControlType value 7, named after V4L2_CTRL_TYPE_BITMASK: a bitmask control;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeBitmask
	// CtrlTypeIntegerMenu is the ControlType value 8, named after V4L2_CTRL_TYPE_INTEGER_MENU: a menu of integer choices;
	// controlTypeToString maps it to a name in the shared control info. The values are numbered from 0 here, and device.go
	// and stream.go convert the go4vl control type to ControlType unchanged.
	CtrlTypeIntegerMenu
)

// Control mappings from V4L2 IDs to shared names
var controlNameToID = map[string]ControlID{
	types.CameraControlBrightness:            CtrlBrightness,
	types.CameraControlContrast:              CtrlContrast,
	types.CameraControlSaturation:            CtrlSaturation,
	types.CameraControlHue:                   CtrlHue,
	types.CameraControlGamma:                 CtrlGamma,
	types.CameraControlExposure:              CtrlExposure,
	types.CameraControlGain:                  CtrlGain,
	types.CameraControlSharpness:             CtrlSharpness,
	types.CameraControlWhiteBalanceTemp:      CtrlWhiteBalanceTemperature,
	types.CameraControlAutoWhiteBalance:      CtrlAutoWhiteBalance,
	types.CameraControlBacklightCompensation: CtrlBacklightCompensation,
	types.CameraControlHFlip:                 CtrlHFlip,
	types.CameraControlVFlip:                 CtrlVFlip,
}

// controlIDToName maps V4L2 control IDs to shared names
var controlIDToName = make(map[ControlID]string)

func init() {
	for name, id := range controlNameToID {
		controlIDToName[id] = name
	}
}

// controlTypeToString converts ControlType to shared string format
func controlTypeToString(ct ControlType) string {
	switch ct {
	case CtrlTypeInteger, CtrlTypeInteger64:
		return "integer"
	case CtrlTypeBoolean:
		return "boolean"
	case CtrlTypeMenu:
		return "menu"
	case CtrlTypeButton:
		return "button"
	case CtrlTypeString:
		return "string"
	case CtrlTypeBitmask:
		return "bitmask"
	case CtrlTypeIntegerMenu:
		return "integer_menu"
	default:
		return "unknown"
	}
}

// pixelFormatDescription returns a human-readable description of a pixel format
func pixelFormatDescription(pf PixelFormat) string {
	switch pf {
	case PixelFmtRGB24:
		return "RGB24 (24-bit RGB)"
	case PixelFmtBGR24:
		return "BGR24 (24-bit BGR)"
	case PixelFmtYUYV:
		return "YUYV (YUV 4:2:2 packed)"
	case PixelFmtUYVY:
		return "UYVY (YUV 4:2:2 packed)"
	case PixelFmtYUV420:
		return "YU12 (YUV 4:2:0 planar)"
	case PixelFmtYUV422P:
		return "422P (YUV 4:2:2 planar)"
	case PixelFmtMJPEG:
		return "MJPEG (Motion JPEG)"
	case PixelFmtH264:
		return "H264 (H.264 compressed)"
	case PixelFmtNV12:
		return "NV12 (YUV 4:2:0 semi-planar)"
	case PixelFmtGREY:
		return "GREY (8-bit grayscale)"
	default:
		return fmt.Sprintf("Unknown (0x%08x)", uint32(pf))
	}
}

// ConvertControlToShared converts internal ControlInfo to shared ControlInfo
func ConvertControlToShared(id ControlID, name string, ctrlType ControlType, min, max, def, step int32, menuItems []string) types.ControlInfo {
	return types.ControlInfo{
		ID:          id,
		Name:        name,
		Description: name,
		Type:        controlTypeToString(ctrlType),
		Min:         min,
		Max:         max,
		Default:     def,
		Step:        step,
		MenuItems:   menuItems,
		Metadata: map[string]any{
			"v4l_id": id,
		},
	}
}
