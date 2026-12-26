package crc

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// TestProcessAllocations: one Process call, warm and with room reserved in the sink, allocates at most this
// many times on frames of 16, 64 and 256 bytes.
func TestProcessAllocations(t *testing.T) {
	codectest.CheckAllocs(t, NewEncoderCRC16(), NewDecoderCRC16(), 1, 1)
}

// TestOutputUnchanged pins the bytes the codec writes: the md5 of the encoding and the decoding (whole and in short
// reads) of 4,000 random frames, as the catalogue-correct CRC-16/IBM-3740 produces them (the hash of the earlier, non-standard CRC-16 was 28e19af9dc4dd3bb614dbe4a2ac44dbd).
func TestOutputUnchanged(t *testing.T) {
	codectest.CheckHash(t, NewEncoderCRC16(), NewDecoderCRC16(), outputHash)
}

const outputHash = "2043e40eca765aa31538834231d64fbd"
