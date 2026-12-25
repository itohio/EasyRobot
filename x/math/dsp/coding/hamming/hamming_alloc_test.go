package hamming

import (
	"io"
	"testing"
	"time"
)

// frameReader is a buffer.Reader[byte] over a frame that can be rewound, so a test counts only what Process allocates.
type frameReader struct {
	data []byte
	off  int
}

func (r *frameReader) Read(p []byte) (int, error) {
	if r.off >= len(r.data) {
		return 0, io.EOF
	}
	n := copy(p, r.data[r.off:])
	r.off += n
	if r.off >= len(r.data) {
		return n, io.EOF
	}
	return n, nil
}
func (r *frameReader) Len() int { return len(r.data) - r.off }
func (r *frameReader) Cap() int { return len(r.data) }

// frameSink is a buffer.Writer[byte] with room reserved by the caller; it records how many Write calls it got.
type frameSink struct {
	b      []byte
	writes int
}

func (s *frameSink) Write(p []byte) (int, error) {
	s.writes++
	s.b = append(s.b, p...)
	return len(p), nil
}
func (s *frameSink) Len() int { return len(s.b) }
func (s *frameSink) Cap() int { return cap(s.b) }

func testFrame(n int) []byte {
	f := make([]byte, n)
	for i := range f {
		f[i] = byte(i*37 + 11)
	}
	return f
}

// TestProcessAllocations pins the allocations of one Process call on a frame, with the destination's room reserved
// and the encoder or decoder warm. Process used to write each output byte with a Write call of its own, and a
// []byte{b} of its own: 2 allocations per input byte to encode, 1 per output byte to decode (33, 129 and 513 to
// encode and 17, 65 and 257 to decode 16, 64 and 256 byte frames). The Encoder is stateless and may be shared, so it
// keeps its one scratch array per call (1 allocation); the Decoder already keeps state and its scratch is kept in it
// (0 after the first call).
func TestProcessAllocations(t *testing.T) {
	for _, n := range []int{16, 64, 256} {
		frame := testFrame(n)
		enc, dec := NewEncoder(), NewDecoder()
		var coded, out frameSink
		coded.b = make([]byte, 0, 2*n)
		out.b = make([]byte, 0, n)
		src := &frameReader{}

		encode := func() { src.data, src.off, coded.b = frame, 0, coded.b[:0]; enc.Process(&coded, src) }
		encode()
		encoded := append([]byte(nil), coded.b...)
		decode := func() { src.data, src.off, out.b = encoded, 0, out.b[:0]; dec.Process(&out, src) }
		decode()

		if got := testing.AllocsPerRun(50, encode); got > 1 {
			t.Errorf("Encoder.Process of %d bytes: %v allocations, want at most 1", n, got)
		}
		if got := testing.AllocsPerRun(50, decode); got != 0 {
			t.Errorf("Decoder.Process of %d bytes: %v allocations, want 0", n, got)
		}
	}
}

// TestProcessWritesOncePerChunk pins that the output of one read of up to 256 input bytes is written with one Write
// call, not one call per byte.
func TestProcessWritesOncePerChunk(t *testing.T) {
	frame := testFrame(64)
	var coded, out frameSink
	NewEncoder().Process(&coded, &frameReader{data: frame})
	if coded.writes != 1 {
		t.Errorf("Encoder.Process of 64 bytes made %d Write calls, want 1", coded.writes)
	}
	NewDecoder().Process(&out, &frameReader{data: coded.b})
	if out.writes != 1 {
		t.Errorf("Decoder.Process of 128 bytes made %d Write calls, want 1", out.writes)
	}
}

// deadline makes the calling test fail the whole run if it is still going after 20 s; call it as `defer deadline(t)()`.
func deadline(t *testing.T) func() {
	timer := time.AfterFunc(20*time.Second, func() { panic(t.Name() + ": did not finish within 20s") })
	return func() { timer.Stop() }
}
