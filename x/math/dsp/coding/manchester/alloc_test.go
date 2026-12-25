package manchester

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// TestProcessAllocations (the decoder's budget is a placeholder: its allocations are ER-READ-CODE-34's): one Process call, warm and with room reserved in the sink, allocates at most this
// many times on frames of 16, 64 and 256 bytes.
func TestProcessAllocations(t *testing.T) {
	codectest.CheckAllocs(t, NewEncoder(), NewDecoder(), 1, 1000)
}

// TestOutputUnchanged pins the bytes the codec writes: the md5 of the encoding and the decoding (whole and in short
// reads) of 4,000 random frames, as main 1b10c87e produced them.
func TestOutputUnchanged(t *testing.T) {
	codectest.CheckHash(t, NewEncoder(), NewDecoder(), outputHash)
}

const outputHash = "dbf2558b4c2c665e7227bb29f6f40961"
