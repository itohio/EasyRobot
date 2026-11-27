package frame

import newframe "github.com/itohio/EasyRobot/x/devices/camera/frame"

// The camera frame protocol lives in x/devices/camera/frame. These are the names
// this package has always had, kept so that the code that imports
// drivers/camera/frame builds unchanged; they are the same types and values,
// not copies.

type (
	Assembler     = newframe.Assembler
	ControlKind   = newframe.ControlKind
	Control       = newframe.Control
	ControlParser = newframe.ControlParser
	Stats         = newframe.Stats
	Decoder       = newframe.Decoder
	Chunk         = newframe.Chunk
	StageTimes    = newframe.StageTimes
	Detection     = newframe.Detection
	Detections    = newframe.Detections
	Encoder       = newframe.Encoder
	Format        = newframe.Format
	Sensor        = newframe.Sensor
	Header        = newframe.Header
	Meta          = newframe.Meta
	Image         = newframe.Image
)

const (
	ControlMagic  = newframe.ControlMagic
	ControlSize   = newframe.ControlSize
	Nak           = newframe.Nak
	Ack           = newframe.Ack
	DetMagic      = newframe.DetMagic
	DetHeaderSize = newframe.DetHeaderSize
	DetSize       = newframe.DetSize
	MaxDetections = newframe.MaxDetections
	Magic         = newframe.Magic
	HeaderSize    = newframe.HeaderSize
	MetaSize      = newframe.MetaSize
	MaxPayload    = newframe.MaxPayload
	MaxChunks     = newframe.MaxChunks
	MaxDataLen    = newframe.MaxDataLen
	Version       = newframe.Version
	FlagFirst     = newframe.FlagFirst
	FlagLast      = newframe.FlagLast
	FlagMeta      = newframe.FlagMeta
	Y8            = newframe.Y8
	RGB565LE      = newframe.RGB565LE
	RGB565BE      = newframe.RGB565BE
	YUYV          = newframe.YUYV
	JPEG          = newframe.JPEG
	RGB888Planar  = newframe.RGB888Planar
	SensorUnknown = newframe.SensorUnknown
	SensorOV7740  = newframe.SensorOV7740
	SensorOV2640  = newframe.SensorOV2640
	SensorOV3660  = newframe.SensorOV3660
	SensorOV5640  = newframe.SensorOV5640
)

var (
	ErrCount         = newframe.ErrCount
	ErrCRC           = newframe.ErrCRC
	ErrShort         = newframe.ErrShort
	ErrVersion       = newframe.ErrVersion
	ErrMeta          = newframe.ErrMeta
	ErrDataLen       = newframe.ErrDataLen
	ErrTooLarge      = newframe.ErrTooLarge
	ErrBadMagic      = newframe.ErrBadMagic
	ErrNoImage       = newframe.ErrNoImage
	ErrChunk         = newframe.ErrChunk
	NewDecoder       = newframe.NewDecoder
	AppendDetections = newframe.AppendDetections
	ParseDetections  = newframe.ParseDetections
	NewEncoder       = newframe.NewEncoder
	ParseHeader      = newframe.ParseHeader
)
