package crsf

// The module side of the parameter protocol: what an ExpressLRS TX module
// serves when a handset reads its parameters. The Append* builders write the
// entry data of one field; split it into chunks of at most ParamChunkMax bytes
// and send each with EncodeParamChunkTo. ParseParamEntry, DecodeParamChunk and
// ParamAssembler read them back.
//
// Names and status texts are written as C strings: they must not contain a
// NUL byte.

// AppendParamCommand appends the entry data of a COMMAND field to dst:
// [parent][type][name NUL][step][timeout][status text NUL]. step is one of the
// CommandStep constants; timeout is in units of 10 ms.
func AppendParamCommand(dst []byte, parent uint8, name string, step, timeout uint8, info string) []byte {
	dst = append(dst, parent, byte(ParamCommand))
	dst = append(dst, name...)
	dst = append(dst, 0, step, timeout)
	dst = append(dst, info...)
	return append(dst, 0)
}

// AppendParamFolder appends the entry data of a FOLDER field to dst:
// [parent][type][name NUL][child field ids][0xFF]. children are the field ids
// of the folder's entries.
func AppendParamFolder(dst []byte, parent uint8, name string, children []uint8) []byte {
	dst = append(dst, parent, byte(ParamFolder))
	dst = append(dst, name...)
	dst = append(dst, 0)
	dst = append(dst, children...)
	return append(dst, 0xFF)
}

// AppendParamInfo appends the entry data of an INFO field to dst:
// [parent][type][name NUL][value NUL].
func AppendParamInfo(dst []byte, parent uint8, name, value string) []byte {
	dst = append(dst, parent, byte(ParamInfo))
	dst = append(dst, name...)
	dst = append(dst, 0)
	dst = append(dst, value...)
	return append(dst, 0)
}

// EncodeParamChunkTo writes one parameter settings entry frame (0x2B) into
// dst and returns its length: [dest][origin][index][chunksRemaining] followed
// by data, a slice of at most ParamChunkMax bytes of the entry. It returns 0
// when data is longer. chunksRemaining counts the chunks still to come after
// this one; the frame does not number itself, the handset counts the chunks it
// asked for. sync is the first byte of the frame (see the package doc).
func EncodeParamChunkTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address, index, chunksRemaining uint8, data []byte) int {
	if len(data) > ParamChunkMax {
		return 0
	}
	dst[2] = byte(TypeParamEntry)
	dst[3] = byte(dest)
	dst[4] = byte(origin)
	dst[5] = index
	dst[6] = chunksRemaining
	copy(dst[7:], data)
	return finish(dst, sync, 5+len(data))
}
