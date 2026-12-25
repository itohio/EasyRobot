// Package codectest is the test kit shared by the line-code and frame-code packages under x/math/dsp/coding: a
// rewindable reader and a counting sink for their Process methods, random frames, and the two checks every one of
// them runs: Process allocates no more than its budget, and its output has not changed.
//
// Only _test.go files import it; nothing in a production build links it.
package codectest

import (
	"crypto/md5"
	"encoding/hex"
	"errors"
	"io"
	"testing"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Reader is a buffer.Reader[byte] over Data that can be rewound with Set. Max, when above 0, caps the bytes one Read
// returns, to split a stream at chosen cuts.
type Reader struct {
	Data []byte
	Max  int
	off  int
}

// Set makes the reader return data from the start, at most max bytes per Read (0: no cap).
func (r *Reader) Set(data []byte, max int) { r.Data, r.Max, r.off = data, max, 0 }

// Read implements buffer.Reader[byte]: a short read at the end carries io.EOF, as buffer.Values does.
func (r *Reader) Read(p []byte) (int, error) {
	if r.off >= len(r.Data) {
		return 0, io.EOF
	}
	if r.Max > 0 && len(p) > r.Max {
		p = p[:r.Max]
	}
	n := copy(p, r.Data[r.off:])
	r.off += n
	if r.off >= len(r.Data) {
		return n, io.EOF
	}
	return n, nil
}

// Len is the number of bytes left.
func (r *Reader) Len() int { return len(r.Data) - r.off }

// Cap is the length of the data.
func (r *Reader) Cap() int { return len(r.Data) }

// Sink is a buffer.Writer[byte] that appends to B and counts the Write calls. Reset keeps B's capacity. When Limit is
// above 0 it takes at most Limit bytes in all, and returns the count it took with an error for the rest, as io.Writer
// asks of a writer that cannot take all of p.
type Sink struct {
	B      []byte
	Writes int
	Limit  int
}

// Reset empties the sink, keeping its capacity.
func (s *Sink) Reset() { s.B, s.Writes = s.B[:0], 0 }

// Write appends p, or as much of it as fits under Limit.
func (s *Sink) Write(p []byte) (int, error) {
	s.Writes++
	if s.Limit > 0 && len(s.B)+len(p) > s.Limit {
		room := max(s.Limit-len(s.B), 0)
		s.B = append(s.B, p[:room]...)
		return room, errFull
	}
	s.B = append(s.B, p...)
	return len(p), nil
}

// Len is the number of bytes held.
func (s *Sink) Len() int { return len(s.B) }

// Cap is the capacity of B.
func (s *Sink) Cap() int { return cap(s.B) }

var errFull = errors.New("codectest: sink full")

var (
	_ buffer.Reader[byte] = (*Reader)(nil)
	_ buffer.Writer[byte] = (*Sink)(nil)
)

// Frame is n bytes of a fixed, uneven pattern.
func Frame(n int) []byte {
	f := make([]byte, n)
	for i := range f {
		f[i] = byte(i*37 + 11)
	}
	return f
}

// xorshift is a fixed pseudo-random sequence, the same on every machine.
type xorshift uint64

func (x *xorshift) next() uint64 {
	*x ^= *x << 13
	*x ^= *x >> 7
	*x ^= *x << 17
	return uint64(*x)
}

// Run processes src through p, from a fresh Reader, into out (emptied first), and returns the bytes written.
func Run(p chain.Processor[byte, byte], src []byte, max int, out *Sink) []byte {
	var r Reader
	r.Set(src, max)
	out.Reset()
	p.Process(out, &r)
	return out.B
}

// CheckAllocs fails unless one Process call of enc on frames of 16, 64 and 256 bytes allocates at most encBudget
// times, and one of dec on what enc made of them at most decBudget times, with the sink's room already reserved and
// both warm. A call is a fresh Reset and a fresh pass over the frame.
func CheckAllocs(t *testing.T, enc, dec chain.Processor[byte, byte], encBudget, decBudget float64) {
	t.Helper()
	for _, n := range []int{16, 64, 256} {
		frame := Frame(n)
		var coded, out Sink
		coded.B = make([]byte, 0, 4*n+512)
		out.B = make([]byte, 0, 4*n+512)
		enc.Reset()
		Run(enc, frame, 0, &coded)
		encoded := append([]byte(nil), coded.B...)
		var r Reader
		encode := func() { enc.Reset(); r.Set(frame, 0); coded.Reset(); enc.Process(&coded, &r) }
		decode := func() { dec.Reset(); r.Set(encoded, 0); out.Reset(); dec.Process(&out, &r) }
		encode()
		decode()
		if got := testing.AllocsPerRun(50, encode); got > encBudget {
			t.Errorf("Encoder.Process of %d bytes: %v allocations, want at most %v", n, got, encBudget)
		}
		if got := testing.AllocsPerRun(50, decode); got > decBudget {
			t.Errorf("Decoder.Process of %d bytes: %v allocations, want at most %v", len(encoded), got, decBudget)
		}
	}
}

// Hash encodes 4,000 random frames of 0 to 300 bytes with enc and decodes the result with dec, once in one pass and
// once split into reads of 1 to 40 bytes, and returns the md5 of every output. It is how a refactor shows that a
// codec's output is the same bytes it was.
func Hash(enc, dec chain.Processor[byte, byte]) string {
	rng := xorshift(0x9E3779B97F4A7C15)
	h := md5.New()
	var coded, whole, split Sink
	for i := 0; i < 4000; i++ {
		frame := make([]byte, rng.next()%301)
		for j := range frame {
			frame[j] = byte(rng.next())
		}
		enc.Reset()
		dec.Reset()
		encoded := Run(enc, frame, 0, &coded)
		h.Write(encoded)
		h.Write(Run(dec, encoded, 0, &whole))
		dec.Reset()
		h.Write(Run(dec, encoded, 1+int(rng.next()%40), &split))
	}
	return hex.EncodeToString(h.Sum(nil))
}

// CheckHash fails unless Hash(enc, dec) is want. Run with want "" to read the hash.
func CheckHash(t *testing.T, enc, dec chain.Processor[byte, byte], want string) {
	t.Helper()
	if got := Hash(enc, dec); got != want {
		t.Errorf("hash of the outputs of 4,000 random frames is %q, want %q", got, want)
	}
}
