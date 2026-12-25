package manchester

import (
	"bytes"
	"crypto/md5"
	"encoding/hex"
	"errors"
	"io"
	"testing"
	"time"
)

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

// frameSink takes at most limit bytes (all of them when limit is 0) and returns an error for the rest.
type frameSink struct {
	b     []byte
	limit int
}

func (s *frameSink) Write(p []byte) (int, error) {
	if s.limit > 0 && len(s.b)+len(p) > s.limit {
		room := s.limit - len(s.b)
		s.b = append(s.b, p[:room]...)
		return room, errors.New("full")
	}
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

// TestDecoderProcessAllocations: Decoder.Process used to allocate its 128-byte output array for every read of 16
// bytes (3, 9 and 33 allocations to decode 16, 64 and 256 byte frames); it is one scratch array per call now.
func TestDecoderProcessAllocations(t *testing.T) {
	for _, n := range []int{16, 64, 256} {
		var coded, out frameSink
		NewEncoder().Process(&coded, &frameReader{data: testFrame(n)})
		out.b = make([]byte, 0, n)
		dec, src := NewDecoder(), &frameReader{}
		decode := func() { dec.Reset(); src.data, src.off, out.b = coded.b, 0, out.b[:0]; dec.Process(&out, src) }
		decode()
		if !bytes.Equal(out.b, testFrame(n)) {
			t.Fatalf("%d bytes did not round-trip", n)
		}
		if got := testing.AllocsPerRun(50, decode); got > 1 {
			t.Errorf("Decoder.Process of %d codeword bytes: %v allocations, want at most 1", len(coded.b), got)
		}
	}
}

// TestDecoderProcessCountsWhatDstTook: Process returns the number of bytes written, so a destination that stops
// taking them ends the count (and the call) where it ended. It used to ignore the Write result and return every
// byte it decoded.
func TestDecoderProcessCountsWhatDstTook(t *testing.T) {
	var coded frameSink
	frame := testFrame(40)
	NewEncoder().Process(&coded, &frameReader{data: frame})
	for _, limit := range []int{1, 7, 8, 9, 25, 39} {
		out := &frameSink{limit: limit}
		n := NewDecoder().Process(out, &frameReader{data: coded.b})
		if n != len(out.b) || !bytes.Equal(out.b, frame[:len(out.b)]) {
			t.Errorf("limit %d: Process returned %d, the sink holds %d bytes", limit, n, len(out.b))
		}
		if len(out.b) != limit {
			t.Errorf("limit %d: the sink holds %d bytes, want the limit", limit, len(out.b))
		}
	}
}

type xorshift uint64

func (x *xorshift) next() uint64 {
	*x ^= *x << 13
	*x ^= *x >> 7
	*x ^= *x << 17
	return uint64(*x)
}

// TestDecoderRandomFramesHash decodes 10,000 random frames of 0 to 300 bytes, as written by the standard and the IEEE
// 802.3 encoders and, for the standard ones, shifted by every bit offset, and hashes what is written; the hash is the
// one main produced before processBytes took its scratch array from Process.
func TestDecoderRandomFramesHash(t *testing.T) {
	timer := time.AfterFunc(20*time.Second, func() { panic("did not finish within 20s") })
	defer timer.Stop()
	rng := xorshift(0x9E3779B97F4A7C15)
	h := md5.New()
	for i := 0; i < 10000; i++ {
		frame := make([]byte, rng.next()%301)
		for j := range frame {
			frame[j] = byte(rng.next())
		}
		for _, mode := range []int{0, 1, 2, 3, 4, 5, 6, 7, 8} {
			var coded, out frameSink
			enc, dec := NewEncoder(), NewDecoder()
			if mode == 8 {
				enc, dec = NewEncoderIEEE8023(), NewDecoderIEEE8023()
			}
			enc.Process(&coded, &frameReader{data: frame})
			dec.SetBitOffset(mode % 8)
			n := dec.Process(&out, &frameReader{data: coded.b})
			if n != len(out.b) {
				t.Fatalf("frame %d mode %d: Process returned %d but wrote %d", i, mode, n, len(out.b))
			}
			h.Write(coded.b)
			h.Write(out.b)
		}
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != randomFramesHash {
		t.Errorf("hash of the outputs of 10,000 random frames is %s, want %s", got, randomFramesHash)
	}
}

const randomFramesHash = "7fef1801124b8ed004edcdbaced625e4" // measured on main 1b10c87e

// failFirstSink takes half of its first write and returns an error for the rest, then takes everything.
type failFirstSink struct {
	b     []byte
	calls int
}

func (s *failFirstSink) Write(p []byte) (int, error) {
	s.calls++
	if s.calls == 1 {
		s.b = append(s.b, p[:len(p)/2]...)
		return len(p) / 2, errors.New("full")
	}
	s.b = append(s.b, p...)
	return len(p), nil
}
func (s *failFirstSink) Len() int { return len(s.b) }
func (s *failFirstSink) Cap() int { return cap(s.b) }

// TestDecoderProcessStopsAtFailedWrite: a failed write ends Process; it does not go on decoding into later writes.
func TestDecoderProcessStopsAtFailedWrite(t *testing.T) {
	var coded frameSink
	NewEncoder().Process(&coded, &frameReader{data: testFrame(40)})
	out := &failFirstSink{}
	if n := NewDecoder().Process(out, &frameReader{data: coded.b}); n != 4 || len(out.b) != 4 || out.calls != 1 {
		t.Errorf("Process returned %d, wrote %d bytes in %d calls, want 4 in 1", n, len(out.b), out.calls)
	}
}
