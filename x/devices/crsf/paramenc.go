package crsf

// Red-commit stubs: signatures only, replaced by the implementations that
// follow.

func AppendParamCommand(dst []byte, parent uint8, name string, step, timeout uint8, info string) []byte {
	return dst
}

func AppendParamFolder(dst []byte, parent uint8, name string, children []uint8) []byte { return dst }

func AppendParamInfo(dst []byte, parent uint8, name, value string) []byte { return dst }

func EncodeParamChunkTo(dst *[MaxFrameSize]byte, sync byte, dest, origin Address, index, chunksRemaining uint8, data []byte) int {
	return 0
}
