package crsf

const (
	// NumChannels is the number of RC channels in a packed channels frame, 16.
	NumChannels     = 16
	channelsPayload = 22 // 16 × 11 bits = 176 bits = 22 bytes

	// Channel value domain (ExpressLRS crsf_protocol.h CRSF_CHANNEL_VALUE_*):
	// 172 is -100 % (988 µs), 992 is centre (1500 µs), 1811 is +100 % (2012 µs).
	// The 11-bit field can carry up to 2047.
	//
	// ChannelMin and ChannelMax are the nominal (100 %) limits; ELRS sends up
	// to 0..2047 for ±125 %.
	ChannelMin uint16 = 172
	// ChannelCenter is the raw tick value of a centred channel, 992; it maps to MicrosecondsCenter.
	ChannelCenter uint16 = 992
	// ChannelMax is the raw tick value of a channel at +100 %, 1811; it maps to MicrosecondsMax. The 11-bit field itself
	// holds up to 2047.
	ChannelMax uint16 = 1811

	// Pulse widths that ChannelMin, ChannelCenter and ChannelMax map to.
	MicrosecondsMin uint16 = 988
	// MicrosecondsCenter is the servo pulse width in µs of ChannelCenter, 1500.
	MicrosecondsCenter uint16 = 1500
	// MicrosecondsMax is the servo pulse width in µs of ChannelMax, 2012.
	MicrosecondsMax uint16 = 2012

	channelField uint16 = 0x7FF // largest 11-bit value
)

// Channels holds 16 RC channel values in raw CRSF ticks (172..1811 nominal).
type Channels struct {
	Ch [NumChannels]uint16
}

// Microseconds converts a channel value to servo pulse width in µs.
func (c *Channels) Microseconds(ch int) uint16 {
	return ticksToMicroseconds(c.Ch[ch])
}

// SetMicroseconds sets a channel value from servo pulse width in µs.
func (c *Channels) SetMicroseconds(ch int, us uint16) {
	c.Ch[ch] = microsecondsToTicks(us)
}

// fmap is the rounding linear map of ExpressLRS crsf_protocol.h (fmap), in
// int32 so the products cannot overflow for 16-bit inputs.
func fmap(x, inMin, inMax, outMin, outMax int32) int32 {
	return ((x-inMin)*(outMax-outMin)*2/(inMax-inMin) + outMin*2 + 1) / 2
}

// ticksToMicroseconds is ExpressLRS CRSF_to_US: 172..1811 -> 988..2012 µs,
// extrapolated outside that range and clamped to 0..65535.
func ticksToMicroseconds(ticks uint16) uint16 {
	r := fmap(int32(ticks), int32(ChannelMin), int32(ChannelMax), int32(MicrosecondsMin), int32(MicrosecondsMax))
	return uint16(min(max(r, 0), 0xFFFF))
}

// microsecondsToTicks is ExpressLRS US_to_CRSF: 988..2012 µs -> 172..1811,
// clamped to the 11-bit field (0..2047) instead of wrapping.
func microsecondsToTicks(us uint16) uint16 {
	r := fmap(int32(us), int32(MicrosecondsMin), int32(MicrosecondsMax), int32(ChannelMin), int32(ChannelMax))
	return uint16(min(max(r, 0), int32(channelField)))
}

// MarshalChannelsTo encodes Channels into dst (must be >= 22 bytes). Returns bytes written.
func MarshalChannelsTo(dst []byte, ch *Channels) int {
	clear(dst[:channelsPayload])
	packChannels(dst[:channelsPayload], ch)
	return channelsPayload
}

// MarshalChannels encodes Channels into a newly allocated 22-byte payload.
func MarshalChannels(ch *Channels) []byte {
	buf := make([]byte, channelsPayload)
	packChannels(buf, ch)
	return buf
}

// UnmarshalChannels decodes a 22-byte payload into Channels.
func UnmarshalChannels(payload []byte) (*Channels, error) {
	ch := &Channels{}
	if err := UnmarshalChannelsInto(payload, ch); err != nil {
		return nil, err
	}
	return ch, nil
}

// UnmarshalChannelsInto decodes a 22-byte payload into ch without allocating.
func UnmarshalChannelsInto(payload []byte, ch *Channels) error {
	if len(payload) < channelsPayload {
		return ErrFrameTooShort
	}
	unpackChannels(payload, ch)
	return nil
}

// packChannels packs 16 × 11-bit values into 22 bytes (little-endian bitstream).
func packChannels(dst []byte, ch *Channels) {
	var bitOffset uint
	for i := range NumChannels {
		v := ch.Ch[i] & 0x7FF
		byteIdx := bitOffset / 8
		bitIdx := bitOffset % 8

		dst[byteIdx] |= byte(v << bitIdx)
		dst[byteIdx+1] |= byte(v >> (8 - bitIdx))
		if bitIdx > 5 {
			dst[byteIdx+2] |= byte(v >> (16 - bitIdx))
		}
		bitOffset += 11
	}
}

// unpackChannels unpacks 22 bytes into 16 × 11-bit channel values.
func unpackChannels(src []byte, ch *Channels) {
	var bitOffset uint
	for i := range NumChannels {
		byteIdx := bitOffset / 8
		bitIdx := bitOffset % 8

		raw := uint32(src[byteIdx]) | uint32(src[byteIdx+1])<<8
		if bitIdx > 5 {
			raw |= uint32(src[byteIdx+2]) << 16
		}
		ch.Ch[i] = uint16((raw >> bitIdx) & 0x7FF)
		bitOffset += 11
	}
}

// DecodeChannels extracts Channels from a TypeChannelsPacked frame.
func DecodeChannels(f *Frame) (*Channels, error) {
	ch := &Channels{}
	if err := DecodeChannelsInto(f, ch); err != nil {
		return nil, err
	}
	return ch, nil
}

// DecodeChannelsInto is DecodeChannels into a caller-owned Channels, without
// allocating.
func DecodeChannelsInto(f *Frame, ch *Channels) error {
	if f.Type != TypeChannelsPacked {
		return ErrTypeMismatch
	}
	return UnmarshalChannelsInto(f.Payload, ch)
}

// EncodeChannels builds a complete Frame containing packed RC channels.
func EncodeChannels(ch *Channels) *Frame {
	return &Frame{
		Type:    TypeChannelsPacked,
		Payload: MarshalChannels(ch),
	}
}
