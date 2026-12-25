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
// reads) of 4,000 random frames. Main 1b10c87e gave 5e05a23859c247f15636ca95c865d890, because its Encoder sent the
// two symbols of a byte in the wrong order. The fixed Encoder's stream equals main's with every pair of symbols
// swapped (md5 a886d48cb52a8ba949c7ee29240057e6 of both), and the decoded stream is now the frames themselves.
func TestOutputUnchanged(t *testing.T) {
	codectest.CheckHash(t, NewEncoder(), NewDecoder(), outputHash)
}

const outputHash = "2096eb6205788c39fdce1e938a19a5fe"
