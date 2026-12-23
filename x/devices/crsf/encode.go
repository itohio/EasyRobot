package crsf

// The *To encoders write a complete frame into a caller-owned buffer and
// return its length, so a sender can reuse one [MaxFrameSize]byte and never
// allocate. sync is the first byte of the frame: AddrFlightController (0xC8)
// on a receiver link, AddrTransmitter (0xEE) from a handset to a TX module.

// finish writes the length byte and CRC of a frame whose type and payload
// occupy dst[2:2+n] and returns the total frame length.
func finish(dst *[MaxFrameSize]byte, sync byte, n int) int {
	dst[0] = sync
	dst[1] = byte(n + 1)
	dst[2+n] = CRC8(dst[2 : 2+n])
	return n + 3
}

// EncodeFrameTo writes a frame of type typ and returns its length, or 0 when
// payload is longer than MaxPayload.
func EncodeFrameTo(dst *[MaxFrameSize]byte, sync byte, typ Type, payload []byte) int {
	if len(payload) > MaxPayload {
		return 0
	}
	dst[2] = byte(typ)
	copy(dst[3:], payload)
	return finish(dst, sync, 1+len(payload))
}

// EncodeChannelsTo writes an RC channels frame (0x16) and returns its length
// (26).
func EncodeChannelsTo(dst *[MaxFrameSize]byte, sync byte, ch *Channels) int {
	dst[2] = byte(TypeChannelsPacked)
	clear(dst[3 : 3+channelsPayload])
	packChannels(dst[3:3+channelsPayload], ch)
	return finish(dst, sync, 1+channelsPayload)
}

// EncodeBindTo writes the bind command (see EncodeBind) and returns its
// length (8).
func EncodeBindTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address) int {
	dst[2] = byte(TypeCommand)
	dst[3] = byte(dest)
	dst[4] = byte(origin)
	dst[5] = byte(CmdRX)
	dst[6] = byte(SubCmdBindRX)
	return finish(dst, sync, 5)
}

// EncodeParamReadTo writes a parameter read request (0x2C) for field index and
// chunk number chunk.
func EncodeParamReadTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address, index, chunk uint8) int {
	dst[2] = byte(TypeParamRead)
	dst[3] = byte(dest)
	dst[4] = byte(origin)
	dst[5] = index
	dst[6] = chunk
	return finish(dst, sync, 5)
}

// EncodeParamWriteByteTo writes a parameter write (0x2D) of a one-byte value,
// for example CommandStepClick to start a ParamCommand.
func EncodeParamWriteByteTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address, index, value uint8) int {
	dst[2] = byte(TypeParamWrite)
	dst[3] = byte(dest)
	dst[4] = byte(origin)
	dst[5] = index
	dst[6] = value
	return finish(dst, sync, 5)
}
