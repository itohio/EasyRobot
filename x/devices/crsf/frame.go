package crsf

import "errors"

const (
	// MaxFrameSize is the largest frame on the wire in bytes, 64: sync, length, type, payload and CRC.
	MaxFrameSize = 64
	// MinFrameSize is the smallest frame on the wire in bytes, 4: sync, length, type and CRC with an empty payload.
	MinFrameSize = 4 // sync + len + type + crc
	// MaxPayload is the largest payload of a frame in bytes, 60 (MaxFrameSize without sync, length, type and CRC).
	MaxPayload = 60 // 64 - sync - len - type - crc

	// Range of the length byte, which counts type, payload and CRC.
	minLengthByte = 2
	maxLengthByte = MaxFrameSize - 2

	// SyncByte is the sync byte 0xC8 that Frame.Marshal writes first; Frame.Unmarshal also accepts a device address as the
	// first byte.
	SyncByte byte = 0xC8
)

// Address identifies a CRSF device on the bus.
type Address byte

const (
	// AddrBroadcast is the device address 0x00 (the broadcast address); Frame.Unmarshal accepts it as the first byte of a
	// frame.
	AddrBroadcast Address = 0x00
	// AddrUSB is the device address 0x10 (USB); Frame.Unmarshal accepts it as the first byte of a frame.
	AddrUSB Address = 0x10
	// AddrBluetooth is the device address 0x12 (Bluetooth); Frame.Unmarshal accepts it as the first byte of a frame.
	AddrBluetooth Address = 0x12
	// AddrOSD is the device address 0x80 (OSD); Frame.Unmarshal accepts it as the first byte of a frame.
	AddrOSD Address = 0x80
	// AddrCurrentSensor is the device address 0xC0 (current sensor); Frame.Unmarshal accepts it as the first byte of a
	// frame.
	AddrCurrentSensor Address = 0xC0
	// AddrGPS is the device address 0xC2 (GPS); Frame.Unmarshal accepts it as the first byte of a frame.
	AddrGPS Address = 0xC2
	// AddrFlightController is the device address 0xC8 (flight controller); Frame.Unmarshal accepts it as the first byte of
	// a frame.
	AddrFlightController Address = 0xC8
	// AddrRaceTag is the device address 0xCC (race tag); Frame.Unmarshal accepts it as the first byte of a frame.
	AddrRaceTag Address = 0xCC
	// AddrVTX is the device address 0xCE (VTX); Frame.Unmarshal accepts it as the first byte of a frame.
	AddrVTX Address = 0xCE
	// AddrRemoteControl is the device address 0xEA (remote control, the RC handset); Frame.Unmarshal accepts it as the
	// first byte of a frame.
	AddrRemoteControl Address = 0xEA
	// AddrReceiver is the device address 0xEC (receiver); Frame.Unmarshal accepts it as the first byte of a frame.
	AddrReceiver Address = 0xEC
	// AddrTransmitter is the device address 0xEE (transmitter module); Frame.Unmarshal accepts it as the first byte of a
	// frame.
	AddrTransmitter Address = 0xEE
)

// Type identifies the frame payload type.
type Type byte

const (
	// TypeGPS is the frame type 0x02: GPS position (GPS).
	TypeGPS Type = 0x02
	// TypeGPSTime is the frame type 0x03: GPS time.
	TypeGPSTime Type = 0x03
	// TypeVario is the frame type 0x07: variometer.
	TypeVario Type = 0x07
	// TypeBattery is the frame type 0x08: battery sensor (Battery).
	TypeBattery Type = 0x08
	// TypeBaroAltitude is the frame type 0x09: barometric altitude and vertical speed (BaroAltitude).
	TypeBaroAltitude Type = 0x09
	// TypeHeartbeat is the frame type 0x0B: heartbeat (Heartbeat).
	TypeHeartbeat Type = 0x0B
	// TypeLinkStats is the frame type 0x14: link statistics (LinkStatistics).
	TypeLinkStats Type = 0x14
	// TypeChannelsPacked is the frame type 0x16: packed RC channels (Channels).
	TypeChannelsPacked Type = 0x16
	// TypeLinkStatsRX is the frame type 0x1C: receiver link statistics (LinkStatsRX).
	TypeLinkStatsRX Type = 0x1C
	// TypeLinkStatsTX is the frame type 0x1D: transmitter link statistics (LinkStatsTX).
	TypeLinkStatsTX Type = 0x1D
	// TypeAttitude is the frame type 0x1E: attitude (Attitude).
	TypeAttitude Type = 0x1E
	// TypeFlightMode is the frame type 0x21: flight mode text (FlightMode).
	TypeFlightMode Type = 0x21

	// Extended frame types (dest + origin in payload)
	TypePingDevices Type = 0x28
	// TypeDeviceInfo is the frame type 0x29: device info. It is an extended frame: the payload starts with a destination
	// and an origin address.
	TypeDeviceInfo Type = 0x29
	// TypeParamEntry is the frame type 0x2B: parameter settings entry (ParamEntry, ParamChunk). It is an extended frame:
	// the payload starts with a destination and an origin address.
	TypeParamEntry Type = 0x2B
	// TypeParamRead is the frame type 0x2C: parameter read request (ParamRead). It is an extended frame: the payload
	// starts with a destination and an origin address.
	TypeParamRead Type = 0x2C
	// TypeParamWrite is the frame type 0x2D: parameter write request (ParamWrite). It is an extended frame: the payload
	// starts with a destination and an origin address.
	TypeParamWrite Type = 0x2D
	// TypeCommand is the frame type 0x32: direct command (Command). It is an extended frame: the payload starts with a
	// destination and an origin address.
	TypeCommand Type = 0x32
	// TypeTimingCorrect is the frame type 0x3A: timing correction. It is an extended frame: the payload starts with a
	// destination and an origin address.
	TypeTimingCorrect Type = 0x3A
	// TypeMSPRequest is the frame type 0x7A: MSP request. It is an extended frame: the payload starts with a destination
	// and an origin address.
	TypeMSPRequest Type = 0x7A
	// TypeMSPResponse is the frame type 0x7B: MSP response. It is an extended frame: the payload starts with a destination
	// and an origin address.
	TypeMSPResponse Type = 0x7B
)

// IsExtended reports whether frames of this type use the extended header
// (destination + origin addresses in the payload prefix).
func (t Type) IsExtended() bool {
	return t >= 0x28
}

var (
	// ErrInvalidSync is returned by Frame.Unmarshal when the first byte is neither SyncByte nor a known device address.
	ErrInvalidSync = errors.New("crsf: invalid sync byte")
	// ErrFrameTooShort is returned when the buffer or payload holds fewer bytes than the frame or message needs.
	ErrFrameTooShort = errors.New("crsf: frame too short")
	// ErrFrameTooLong is declared for a frame larger than MaxFrameSize; nothing in this module returns it (Frame.Unmarshal
	// reports ErrInvalidLength and Frame.Marshal ErrPayloadTooLarge).
	ErrFrameTooLong = errors.New("crsf: frame exceeds max size")
	// ErrInvalidLength is returned by Frame.Unmarshal when the length byte is outside 2..62, the range of type, payload
	// and CRC.
	ErrInvalidLength = errors.New("crsf: length field out of range")
	// ErrCRCMismatch is returned when the CRC8 of a frame, or the command CRC8 of a command, does not match its payload.
	ErrCRCMismatch = errors.New("crsf: CRC mismatch")
	// ErrPayloadTooLarge is returned by Frame.Marshal when the payload is longer than MaxPayload.
	ErrPayloadTooLarge = errors.New("crsf: payload exceeds max size")
	// ErrTypeMismatch is returned by a Decode function when the frame is not of the type it decodes.
	ErrTypeMismatch = errors.New("crsf: unexpected frame type")
)

// Frame is a decoded CRSF frame with raw payload.
type Frame struct {
	Type    Type
	Payload []byte
}

// Dest returns the destination address for extended frames.
// Returns AddrBroadcast for broadcast frames.
func (f *Frame) Dest() Address {
	if !f.Type.IsExtended() || len(f.Payload) < 2 {
		return AddrBroadcast
	}
	return Address(f.Payload[0])
}

// Origin returns the origin address for extended frames.
// Returns AddrBroadcast for broadcast frames.
func (f *Frame) Origin() Address {
	if !f.Type.IsExtended() || len(f.Payload) < 2 {
		return AddrBroadcast
	}
	return Address(f.Payload[1])
}

// ExtPayload returns the payload without the extended header (dest + origin).
// For broadcast frames, returns the full payload.
func (f *Frame) ExtPayload() []byte {
	if !f.Type.IsExtended() || len(f.Payload) < 2 {
		return f.Payload
	}
	return f.Payload[2:]
}

// Marshal serializes the frame into buf and returns bytes written.
// buf must be at least MaxFrameSize bytes.
func (f *Frame) Marshal(buf []byte) (int, error) {
	frameLen := 2 + len(f.Payload) // type + payload + crc
	total := 2 + frameLen          // sync + len + (type + payload + crc)
	if len(f.Payload) > MaxPayload {
		return 0, ErrPayloadTooLarge
	}
	if len(buf) < total {
		return 0, ErrFrameTooShort
	}

	buf[0] = SyncByte
	buf[1] = byte(frameLen)
	buf[2] = byte(f.Type)
	copy(buf[3:], f.Payload)
	buf[total-1] = CRC8(buf[2 : total-1])
	return total, nil
}

// Unmarshal parses a raw frame from buf. The resulting Payload is a sub-slice
// of buf (zero-copy). Caller must not mutate buf while the Frame is in use.
// Returns the number of bytes consumed from buf.
func (f *Frame) Unmarshal(buf []byte) (int, error) {
	if len(buf) < MinFrameSize {
		return 0, ErrFrameTooShort
	}
	if buf[0] != SyncByte && !isDeviceAddress(buf[0]) {
		return 0, ErrInvalidSync
	}

	frameLen := int(buf[1])
	if frameLen < minLengthByte || frameLen > maxLengthByte {
		return 0, ErrInvalidLength
	}

	total := 2 + frameLen
	if len(buf) < total {
		return 0, ErrFrameTooShort
	}

	if CRC8(buf[2:total-1]) != buf[total-1] {
		return 0, ErrCRCMismatch
	}

	f.Type = Type(buf[2])
	payloadLen := frameLen - 2 // subtract type and crc
	if payloadLen > 0 {
		f.Payload = buf[3 : 3+payloadLen]
	} else {
		f.Payload = nil
	}
	return total, nil
}

func isDeviceAddress(b byte) bool {
	switch Address(b) {
	case AddrBroadcast, AddrUSB, AddrBluetooth, AddrOSD,
		AddrCurrentSensor, AddrGPS, AddrFlightController,
		AddrRaceTag, AddrVTX, AddrRemoteControl, AddrReceiver, AddrTransmitter:
		return true
	}
	return false
}

// crc8tab is the lookup table for CRC8 with polynomial 0xD5.
var crc8tab = [256]byte{
	0x00, 0xD5, 0x7F, 0xAA, 0xFE, 0x2B, 0x81, 0x54,
	0x29, 0xFC, 0x56, 0x83, 0xD7, 0x02, 0xA8, 0x7D,
	0x52, 0x87, 0x2D, 0xF8, 0xAC, 0x79, 0xD3, 0x06,
	0x7B, 0xAE, 0x04, 0xD1, 0x85, 0x50, 0xFA, 0x2F,
	0xA4, 0x71, 0xDB, 0x0E, 0x5A, 0x8F, 0x25, 0xF0,
	0x8D, 0x58, 0xF2, 0x27, 0x73, 0xA6, 0x0C, 0xD9,
	0xF6, 0x23, 0x89, 0x5C, 0x08, 0xDD, 0x77, 0xA2,
	0xDF, 0x0A, 0xA0, 0x75, 0x21, 0xF4, 0x5E, 0x8B,
	0x9D, 0x48, 0xE2, 0x37, 0x63, 0xB6, 0x1C, 0xC9,
	0xB4, 0x61, 0xCB, 0x1E, 0x4A, 0x9F, 0x35, 0xE0,
	0xCF, 0x1A, 0xB0, 0x65, 0x31, 0xE4, 0x4E, 0x9B,
	0xE6, 0x33, 0x99, 0x4C, 0x18, 0xCD, 0x67, 0xB2,
	0x39, 0xEC, 0x46, 0x93, 0xC7, 0x12, 0xB8, 0x6D,
	0x10, 0xC5, 0x6F, 0xBA, 0xEE, 0x3B, 0x91, 0x44,
	0x6B, 0xBE, 0x14, 0xC1, 0x95, 0x40, 0xEA, 0x3F,
	0x42, 0x97, 0x3D, 0xE8, 0xBC, 0x69, 0xC3, 0x16,
	0xEF, 0x3A, 0x90, 0x45, 0x11, 0xC4, 0x6E, 0xBB,
	0xC6, 0x13, 0xB9, 0x6C, 0x38, 0xED, 0x47, 0x92,
	0xBD, 0x68, 0xC2, 0x17, 0x43, 0x96, 0x3C, 0xE9,
	0x94, 0x41, 0xEB, 0x3E, 0x6A, 0xBF, 0x15, 0xC0,
	0x4B, 0x9E, 0x34, 0xE1, 0xB5, 0x60, 0xCA, 0x1F,
	0x62, 0xB7, 0x1D, 0xC8, 0x9C, 0x49, 0xE3, 0x36,
	0x19, 0xCC, 0x66, 0xB3, 0xE7, 0x32, 0x98, 0x4D,
	0x30, 0xE5, 0x4F, 0x9A, 0xCE, 0x1B, 0xB1, 0x64,
	0x72, 0xA7, 0x0D, 0xD8, 0x8C, 0x59, 0xF3, 0x26,
	0x5B, 0x8E, 0x24, 0xF1, 0xA5, 0x70, 0xDA, 0x0F,
	0x20, 0xF5, 0x5F, 0x8A, 0xDE, 0x0B, 0xA1, 0x74,
	0x09, 0xDC, 0x76, 0xA3, 0xF7, 0x22, 0x88, 0x5D,
	0xD6, 0x03, 0xA9, 0x7C, 0x28, 0xFD, 0x57, 0x82,
	0xFF, 0x2A, 0x80, 0x55, 0x01, 0xD4, 0x7E, 0xAB,
	0x84, 0x51, 0xFB, 0x2E, 0x7A, 0xAF, 0x05, 0xD0,
	0xAD, 0x78, 0xD2, 0x07, 0x53, 0x86, 0x2C, 0xF9,
}

// CRC8 computes the CRSF CRC8 (polynomial 0xD5) over data.
func CRC8(data []byte) byte {
	var crc byte
	for _, b := range data {
		crc = crc8tab[crc^b]
	}
	return crc
}

// commandCRC8tab is the lookup table for Command CRC8 (polynomial 0xBA).
var commandCRC8tab = [256]byte{
	0x00, 0xBA, 0xCE, 0x74, 0x26, 0x9C, 0xE8, 0x52,
	0x4C, 0xF6, 0x82, 0x38, 0x6A, 0xD0, 0xA4, 0x1E,
	0x98, 0x22, 0x56, 0xEC, 0xBE, 0x04, 0x70, 0xCA,
	0xD4, 0x6E, 0x1A, 0xA0, 0xF2, 0x48, 0x3C, 0x86,
	0x8A, 0x30, 0x44, 0xFE, 0xAC, 0x16, 0x62, 0xD8,
	0xC6, 0x7C, 0x08, 0xB2, 0xE0, 0x5A, 0x2E, 0x94,
	0x12, 0xA8, 0xDC, 0x66, 0x34, 0x8E, 0xFA, 0x40,
	0x5E, 0xE4, 0x90, 0x2A, 0x78, 0xC2, 0xB6, 0x0C,
	0xAE, 0x14, 0x60, 0xDA, 0x88, 0x32, 0x46, 0xFC,
	0xE2, 0x58, 0x2C, 0x96, 0xC4, 0x7E, 0x0A, 0xB0,
	0x36, 0x8C, 0xF8, 0x42, 0x10, 0xAA, 0xDE, 0x64,
	0x7A, 0xC0, 0xB4, 0x0E, 0x5C, 0xE6, 0x92, 0x28,
	0x24, 0x9E, 0xEA, 0x50, 0x02, 0xB8, 0xCC, 0x76,
	0x68, 0xD2, 0xA6, 0x1C, 0x4E, 0xF4, 0x80, 0x3A,
	0xBC, 0x06, 0x72, 0xC8, 0x9A, 0x20, 0x54, 0xEE,
	0xF0, 0x4A, 0x3E, 0x84, 0xD6, 0x6C, 0x18, 0xA2,
	0xE6, 0x5C, 0x28, 0x92, 0xC0, 0x7A, 0x0E, 0xB4,
	0xAA, 0x10, 0x64, 0xDE, 0x8C, 0x36, 0x42, 0xF8,
	0x7E, 0xC4, 0xB0, 0x0A, 0x58, 0xE2, 0x96, 0x2C,
	0x32, 0x88, 0xFC, 0x46, 0x14, 0xAE, 0xDA, 0x60,
	0x6C, 0xD6, 0xA2, 0x18, 0x4A, 0xF0, 0x84, 0x3E,
	0x20, 0x9A, 0xEE, 0x54, 0x06, 0xBC, 0xC8, 0x72,
	0xF4, 0x4E, 0x3A, 0x80, 0xD2, 0x68, 0x1C, 0xA6,
	0xB8, 0x02, 0x76, 0xCC, 0x9E, 0x24, 0x50, 0xEA,
	0x48, 0xF2, 0x86, 0x3C, 0x6E, 0xD4, 0xA0, 0x1A,
	0x04, 0xBE, 0xCA, 0x70, 0x22, 0x98, 0xEC, 0x56,
	0xD0, 0x6A, 0x1E, 0xA4, 0xF6, 0x4C, 0x38, 0x82,
	0x9C, 0x26, 0x52, 0xE8, 0xBA, 0x00, 0x74, 0xCE,
	0xC2, 0x78, 0x0C, 0xB6, 0xE4, 0x5E, 0x2A, 0x90,
	0x8E, 0x34, 0x40, 0xFA, 0xA8, 0x12, 0x66, 0xDC,
	0x5A, 0xE0, 0x94, 0x2E, 0x7C, 0xC6, 0xB2, 0x08,
	0x16, 0xAC, 0xD8, 0x62, 0x30, 0x8A, 0xFE, 0x44,
}

// CommandCRC8 computes CRC8 for direct command payloads (polynomial 0xBA).
// Input must include: frame type byte, dest, origin, command ID, and payload.
func CommandCRC8(data []byte) byte {
	var crc byte
	for _, b := range data {
		crc = commandCRC8tab[crc^b]
	}
	return crc
}
