package four5b

import (
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// TestProcessAllocations: one Process call, warm and with room reserved in the sink, allocates at most this
// many times on frames of 16, 64 and 256 bytes.
func TestProcessAllocations(t *testing.T) {
	codectest.CheckAllocs(t, NewEncoder(), NewDecoder(), 1, 0)
}

// TestOutputUnchanged pins the bytes the codec writes: the md5 of the encoding and the decoding (whole and in short
// reads) of 4,000 random frames, as main 1b10c87e produced them. The Encoder's output changes by design in the commit that fixes the nibble order,
// and so does this hash.
func TestOutputUnchanged(t *testing.T) {
	codectest.CheckHash(t, NewEncoder(), NewDecoder(), outputHash)
}

const outputHash = "5e05a23859c247f15636ca95c865d890"
