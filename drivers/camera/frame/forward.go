package frame

import newframe "github.com/itohio/EasyRobot/x/devices/camera/frame"

// The camera frame protocol lives in x/devices/camera/frame. These are the names
// this package has always had, kept so that the code that imports
// drivers/camera/frame builds unchanged; they are the same types and values,
// not copies.

type (
	// Assembler is x/devices/camera/frame.Assembler: it rebuilds images from chunks that may arrive out of order (chunk
	// resend), one image at a time; not safe for concurrent use.
	Assembler = newframe.Assembler
	// ControlKind is x/devices/camera/frame.ControlKind, the kind of a Control message: Nak (1) or Ack (2).
	ControlKind = newframe.ControlKind
	// Control is x/devices/camera/frame.Control, one receiver-to-sender message: a Kind, the image Seq it concerns and,
	// for a Nak, the Chunk to resend.
	Control = newframe.Control
	// ControlParser is x/devices/camera/frame.ControlParser: it finds Control messages in a byte stream, one byte at a
	// time through Feed, without allocating.
	ControlParser = newframe.ControlParser
	// Stats is x/devices/camera/frame.Stats: it counts what a Decoder has seen: images, CRC errors, dropped and lost
	// images, and text bytes.
	Stats = newframe.Stats
	// Decoder is x/devices/camera/frame.Decoder: it reads frame v1 chunks from a byte stream and reassembles images; bytes
	// that belong to no valid chunk go to its Text writer. Not safe for concurrent use.
	Decoder = newframe.Decoder
	// Chunk is x/devices/camera/frame.Chunk, one CRC-valid chunk, a Header and a Payload copy owned by the caller, for
	// receivers that reassemble themselves.
	Chunk = newframe.Chunk
	// StageTimes is x/devices/camera/frame.StageTimes, the device's stage durations for one frame in microseconds:
	// capture, letterbox, detect and send.
	StageTimes = newframe.StageTimes
	// Detection is x/devices/camera/frame.Detection, one detected object: a class id, a Q0.16 score (Score/65535) and a
	// box in image pixels.
	Detection = newframe.Detection
	// Detections is x/devices/camera/frame.Detections, a detection record: what a detector found in image Seq (Width by
	// Height pixels), with the stage times.
	Detections = newframe.Detections
	// Encoder is x/devices/camera/frame.Encoder: it writes images as frame v1 chunks to an io.Writer and keeps the last
	// image for Resend; not safe for concurrent use.
	Encoder = newframe.Encoder
	// Format is x/devices/camera/frame.Format, the pixel format of an image (Y8, RGB565LE, RGB565BE, YUYV, JPEG or
	// RGB888Planar), a uint8 on the wire.
	Format = newframe.Format
	// Sensor is x/devices/camera/frame.Sensor: it identifies the camera sensor that produced an image (SensorUnknown,
	// SensorOV7740, SensorOV2640, SensorOV3660 or SensorOV5640), a uint8 on the wire.
	Sensor = newframe.Sensor
	// Header is x/devices/camera/frame.Header, a decoded chunk header: frame sequence number, chunk index and count,
	// payload length, flags, device timestamp in microseconds and CRC.
	Header = newframe.Header
	// Meta is x/devices/camera/frame.Meta: it describes the image a frame carries: Width and Height in pixels, Format,
	// Stride, DataLen and Sensor; on the wire it is the first 16 bytes of the first chunk's payload.
	Meta = newframe.Meta
	// Image is x/devices/camera/frame.Image, one decoded image: its Seq, the TS of its first chunk in microseconds, its
	// Meta and its own Data slice.
	Image = newframe.Image
)

const (
	// ControlMagic is x/devices/camera/frame.ControlMagic, the magic of a control message; on the wire it reads "ERIN"
	// (0x4E495245).
	ControlMagic = newframe.ControlMagic
	// ControlSize is x/devices/camera/frame.ControlSize, the size of a control message in bytes, 16.
	ControlSize = newframe.ControlSize
	// Nak is x/devices/camera/frame.Nak, the ControlKind that asks the sender to resend the chunk numbered Control.Chunk
	// of image Control.Seq (value 1).
	Nak = newframe.Nak
	// Ack is x/devices/camera/frame.Ack, the ControlKind that tells the sender image Control.Seq is complete (value 2);
	// Control.Chunk is 0.
	Ack = newframe.Ack
	// DetMagic is x/devices/camera/frame.DetMagic, the magic of a detection record; on the wire it reads "ERID"
	// (0x44495245).
	DetMagic = newframe.DetMagic
	// DetHeaderSize is x/devices/camera/frame.DetHeaderSize, the size of a detection record's header in bytes, 32.
	DetHeaderSize = newframe.DetHeaderSize
	// DetSize is x/devices/camera/frame.DetSize, the size of one Detection in a record in bytes, 12.
	DetSize = newframe.DetSize
	// MaxDetections is x/devices/camera/frame.MaxDetections, the largest detection count of one record, 64.
	MaxDetections = newframe.MaxDetections
	// Magic is x/devices/camera/frame.Magic, the magic of a chunk; on the wire it reads "ERIM" (0x4D495245).
	Magic = newframe.Magic
	// HeaderSize is x/devices/camera/frame.HeaderSize, the size of a chunk header in bytes, 24.
	HeaderSize = newframe.HeaderSize
	// MetaSize is x/devices/camera/frame.MetaSize, the size of the image meta block in bytes, 16.
	MetaSize = newframe.MetaSize
	// MaxPayload is x/devices/camera/frame.MaxPayload, the largest payload of one chunk in bytes, 4096.
	MaxPayload = newframe.MaxPayload
	// MaxChunks is x/devices/camera/frame.MaxChunks, the largest chunk count of one image, 0xFFFF (chunk_cnt is 16 bits).
	MaxChunks = newframe.MaxChunks
	// MaxDataLen is x/devices/camera/frame.MaxDataLen, the largest image data length one image can carry:
	// MaxChunks*MaxPayload less the MetaSize bytes of meta.
	MaxDataLen = newframe.MaxDataLen
	// Version is x/devices/camera/frame.Version, the meta version byte that is written and accepted, 1.
	Version = newframe.Version
	// FlagFirst is x/devices/camera/frame.FlagFirst, the Header flag bit set on the first chunk of an image (bit 0).
	FlagFirst = newframe.FlagFirst
	// FlagLast is x/devices/camera/frame.FlagLast, the Header flag bit set on the last chunk of an image (bit 1).
	FlagLast = newframe.FlagLast
	// FlagMeta is x/devices/camera/frame.FlagMeta, the Header flag bit set when the payload starts with a Meta, on the
	// first chunk only (bit 2).
	FlagMeta = newframe.FlagMeta
	// Y8 is x/devices/camera/frame.Y8, the Format of 8-bit grey pixels (1).
	Y8 = newframe.Y8
	// RGB565LE is x/devices/camera/frame.RGB565LE, the Format of RGB565 pixels as little-endian 16-bit words (2).
	RGB565LE = newframe.RGB565LE
	// RGB565BE is x/devices/camera/frame.RGB565BE, the Format of RGB565 pixels as big-endian 16-bit words (3).
	RGB565BE = newframe.RGB565BE
	// YUYV is x/devices/camera/frame.YUYV, the Format of YUV 4:2:2 pixels in byte order Y0 U Y1 V (4); the width must be
	// even.
	YUYV = newframe.YUYV
	// JPEG is x/devices/camera/frame.JPEG, the Format of a JPEG file (5); DataLen is the exact file length.
	JPEG = newframe.JPEG
	// RGB888Planar is x/devices/camera/frame.RGB888Planar, the Format of three planes, R then G then B (6); a Stride
	// counts all three planes.
	RGB888Planar = newframe.RGB888Planar
	// SensorUnknown is x/devices/camera/frame.SensorUnknown, the Sensor id 0, for a sensor not named in format v1.
	SensorUnknown = newframe.SensorUnknown
	// SensorOV7740 is x/devices/camera/frame.SensorOV7740, the Sensor id of the OV7740 (1).
	SensorOV7740 = newframe.SensorOV7740
	// SensorOV2640 is x/devices/camera/frame.SensorOV2640, the Sensor id of the OV2640 (2).
	SensorOV2640 = newframe.SensorOV2640
	// SensorOV3660 is x/devices/camera/frame.SensorOV3660, the Sensor id of the OV3660 (3).
	SensorOV3660 = newframe.SensorOV3660
	// SensorOV5640 is x/devices/camera/frame.SensorOV5640, the Sensor id of the OV5640 (4).
	SensorOV5640 = newframe.SensorOV5640
)

var (
	// ErrCount is x/devices/camera/frame.ErrCount, returned by ParseDetections for a detection count above MaxDetections.
	ErrCount = newframe.ErrCount
	// ErrCRC is x/devices/camera/frame.ErrCRC, returned by ParseDetections for a CRC mismatch.
	ErrCRC = newframe.ErrCRC
	// ErrShort is x/devices/camera/frame.ErrShort, returned for a buffer too short for the header, meta or detection
	// record being decoded.
	ErrShort = newframe.ErrShort
	// ErrVersion is x/devices/camera/frame.ErrVersion, returned by Meta.UnmarshalBinary for a version byte other than
	// Version.
	ErrVersion = newframe.ErrVersion
	// ErrMeta is x/devices/camera/frame.ErrMeta, returned for an invalid image meta: by Meta.Validate, by
	// Encoder.WriteImage for a Format that is not known, and by ParseDetections for a zero width or height.
	ErrMeta = newframe.ErrMeta
	// ErrDataLen is x/devices/camera/frame.ErrDataLen, returned by Encoder.WriteImage when a non-zero Meta.DataLen differs
	// from the length of the data.
	ErrDataLen = newframe.ErrDataLen
	// ErrTooLarge is x/devices/camera/frame.ErrTooLarge, returned by Encoder.WriteImage when the data is longer than
	// MaxDataLen.
	ErrTooLarge = newframe.ErrTooLarge
	// ErrBadMagic is x/devices/camera/frame.ErrBadMagic, returned by ParseHeader and ParseDetections when the magic is
	// wrong.
	ErrBadMagic = newframe.ErrBadMagic
	// ErrNoImage is x/devices/camera/frame.ErrNoImage, returned by Encoder.Resend before any image was written.
	ErrNoImage = newframe.ErrNoImage
	// ErrChunk is x/devices/camera/frame.ErrChunk, returned by Encoder.Resend for a chunk index outside the last image.
	ErrChunk = newframe.ErrChunk
	// NewDecoder is a variable holding x/devices/camera/frame.NewDecoder; it returns a Decoder reading from r through an
	// internal buffer.
	NewDecoder = newframe.NewDecoder
	// AppendDetections is a variable holding x/devices/camera/frame.AppendDetections; it appends the wire form of a
	// detection record to b and returns it; it does not allocate when b has room, and writes at most MaxDetections
	// entries.
	AppendDetections = newframe.AppendDetections
	// ParseDetections is a variable holding x/devices/camera/frame.ParseDetections; it decodes the detection record at the
	// start of b and returns it with the number of bytes it occupies, or one of ErrShort, ErrBadMagic, ErrCount, ErrMeta
	// and ErrCRC.
	ParseDetections = newframe.ParseDetections
	// NewEncoder is a variable holding x/devices/camera/frame.NewEncoder; it returns an Encoder writing to w whose first
	// image gets sequence number 0.
	NewEncoder = newframe.NewEncoder
	// ParseHeader is a variable holding x/devices/camera/frame.ParseHeader; it decodes a chunk header from b, checking the
	// magic only (ErrShort, ErrBadMagic); Header.Valid applies the receiver's bounds.
	ParseHeader = newframe.ParseHeader
)
