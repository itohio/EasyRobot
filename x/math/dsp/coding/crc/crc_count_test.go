package crc

import (
	"bytes"
	"testing"

	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/codectest"
)

// TestEncoderCountsWhatDstTook: Process returns the number of bytes written. It used to return the data read plus the
// CRC length in every case: for empty input, which writes nothing, and when the destination took only part of the
// frame.
func TestEncoderCountsWhatDstTook(t *testing.T) {
	enc := NewEncoderCRC16()

	// Empty input writes nothing, so it counts nothing, and so does the size query.
	var out codectest.Sink
	if n := enc.Process(&out, &codectest.Reader{}); n != 0 || len(out.B) != 0 {
		t.Errorf("empty input: Process returned %d and wrote %d bytes, want 0 and 0", n, len(out.B))
	}
	if n := enc.Process(nil, &codectest.Reader{}); n != 0 {
		t.Errorf("empty input: size query returned %d, want 0", n)
	}

	// A whole frame: data, then the CRC.
	frame := codectest.Frame(40)
	whole := append([]byte(nil), codectest.Run(enc, frame, 0, &out)...)
	if len(whole) != 42 || !bytes.Equal(whole[:40], frame) {
		t.Fatalf("a 40 byte frame became %d bytes", len(whole))
	}
	if n := enc.Process(nil, &codectest.Reader{Data: frame}); n != 42 {
		t.Errorf("size query of a 40 byte frame returned %d, want 42", n)
	}

	// A destination that takes only part of it: the count is what it took, whether it stops in the data or in the CRC.
	for limit := 1; limit < 42; limit++ {
		sink := codectest.Sink{Limit: limit}
		var r codectest.Reader
		r.Set(frame, 0)
		if n := enc.Process(&sink, &r); n != limit || !bytes.Equal(sink.B, whole[:limit]) {
			t.Errorf("limit %d: Process returned %d, the sink holds %d bytes", limit, n, len(sink.B))
		}
	}
}
