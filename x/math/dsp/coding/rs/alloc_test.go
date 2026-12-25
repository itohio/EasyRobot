package rs

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// TestProcessAllocations: one Process call, warm and with room reserved in the sink, allocates at most this
// many times on frames of 16, 64 and 256 bytes.
func TestProcessAllocations(t *testing.T) {
	codectest.CheckAllocs(t, NewEncoder(32, 16), NewDecoder(32, 16), 0, 0)
}

// TestOutputUnchanged pins the bytes the codec writes: the md5 of the encoding and the decoding (whole and in short
// reads) of 4,000 random frames, as main 1b10c87e produced them.
func TestOutputUnchanged(t *testing.T) {
	codectest.CheckHash(t, NewEncoder(32, 16), NewDecoder(32, 16), outputHash)
}

const outputHash = "76bbb0bd585d443c6f05e546ad728e19"
