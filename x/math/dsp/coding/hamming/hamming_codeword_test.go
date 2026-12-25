package hamming

import (
	"bytes"
	"crypto/md5"
	"encoding/hex"
	"errors"
	"testing"
)

// refEncode is the Hamming(7,4) codeword of a nibble, built from the definition: positions 1 to 7 (bit position-1 of the
// byte), parity bits at the powers of two (1, 2, 4), data bits d1..d4 (nibble bits 0..3) at 3, 5, 6, 7, and each
// parity bit the XOR of the bits at the positions that have its power of two set.
func refEncode(nibble byte) byte {
	var bits [8]byte // 1-indexed
	bits[3], bits[5], bits[6], bits[7] = nibble&1, nibble>>1&1, nibble>>2&1, nibble>>3&1
	for _, p := range []int{1, 2, 4} {
		for pos := 1; pos <= 7; pos++ {
			if pos != p && pos&p != 0 {
				bits[p] ^= bits[pos]
			}
		}
	}
	var cw byte
	for pos := 1; pos <= 7; pos++ {
		cw |= bits[pos] << (pos - 1)
	}
	return cw
}

// refDecode is the nibble of a codeword by the textbook syndrome: the XOR of the positions of the set bits is the
// position of a single flipped bit (0 for none). Bit 7 of the byte is not part of the code and is ignored.
func refDecode(cw byte) byte {
	syndrome := 0
	for pos := 1; pos <= 7; pos++ {
		if cw>>(pos-1)&1 == 1 {
			syndrome ^= pos
		}
	}
	if syndrome != 0 {
		cw ^= 1 << (syndrome - 1)
	}
	return cw>>2&1 | (cw>>4&1)<<1 | (cw>>5&1)<<2 | (cw>>6&1)<<3
}

// TestEncodeEveryByte checks the encoder against the definition for all 256 input bytes: the low nibble's codeword
// first, then the high nibble's.
func TestEncodeEveryByte(t *testing.T) {
	for b := 0; b < 256; b++ {
		var out frameSink
		if n := NewEncoder().Process(&out, &frameReader{data: []byte{byte(b)}}); n != 2 {
			t.Fatalf("byte %#x: Process returned %d, want 2", b, n)
		}
		want := []byte{refEncode(byte(b) & 0xF), refEncode(byte(b) >> 4)}
		if !bytes.Equal(out.b, want) {
			t.Fatalf("byte %#x: encoded %#x, want %#x", b, out.b, want)
		}
	}
}

// TestDecodeEveryCodewordByte checks the decoder against the textbook syndrome decoder for all 256 values of a
// codeword byte in both positions of a pair: the 16 valid codewords, every single-bit error of each (corrected), every
// double-bit error (decoded to whatever the syndrome says, undetected) and the unused bit 7.
func TestDecodeEveryCodewordByte(t *testing.T) {
	for lo := 0; lo < 256; lo++ {
		for hi := 0; hi < 256; hi += 5 { // every low codeword with 52 high ones; the high one is covered below
			var out frameSink
			NewDecoder().Process(&out, &frameReader{data: []byte{byte(lo), byte(hi)}})
			want := refDecode(byte(lo)) | refDecode(byte(hi))<<4
			if len(out.b) != 1 || out.b[0] != want {
				t.Fatalf("codewords %#x %#x: decoded %#x, want %#x", lo, hi, out.b, want)
			}
		}
	}
	for hi := 0; hi < 256; hi++ {
		var out frameSink
		NewDecoder().Process(&out, &frameReader{data: []byte{0x2A, byte(hi)}})
		if want := refDecode(0x2A) | refDecode(byte(hi))<<4; len(out.b) != 1 || out.b[0] != want {
			t.Fatalf("codewords 0x2a %#x: decoded %#x, want %#x", hi, out.b, want)
		}
	}
}

// TestSingleBitErrorsInEveryPositionOfAFrame flips each of the 8 bits of each of the 128 codeword bytes of a 64-byte
// frame, one at a time: bits 0 to 6 are corrected, bit 7 is not part of the code and is ignored.
func TestSingleBitErrorsInEveryPositionOfAFrame(t *testing.T) {
	defer deadline(t)()
	frame := testFrame(64)
	var coded frameSink
	NewEncoder().Process(&coded, &frameReader{data: frame})
	if len(coded.b) != 128 {
		t.Fatalf("encoded %d bytes, want 128", len(coded.b))
	}
	dec := NewDecoder()
	for k := range coded.b {
		for bit := 0; bit < 8; bit++ {
			bad := append([]byte(nil), coded.b...)
			bad[k] ^= 1 << bit
			var out frameSink
			dec.Reset()
			if n := dec.Process(&out, &frameReader{data: bad}); n != 64 || !bytes.Equal(out.b, frame) {
				t.Fatalf("flipping bit %d of codeword %d: decoded %d bytes, equal to the frame: %v", bit, k, n, bytes.Equal(out.b, frame))
			}
		}
	}
}

// TestEmptyAndOddInput: nothing in is nothing out and no Write; an odd number of codeword bytes decodes the whole
// pairs and keeps the last byte until the next call brings its partner (Reset drops it).
func TestEmptyAndOddInput(t *testing.T) {
	var out frameSink
	if n := NewEncoder().Process(&out, &frameReader{}); n != 0 || out.writes != 0 {
		t.Errorf("Encoder on empty input: returned %d, %d Write calls, want 0 and 0", n, out.writes)
	}
	if n := NewDecoder().Process(&out, &frameReader{}); n != 0 || out.writes != 0 {
		t.Errorf("Decoder on empty input: returned %d, %d Write calls, want 0 and 0", n, out.writes)
	}

	dec := NewDecoder()
	coded := []byte{refEncode(0x1), refEncode(0x2), refEncode(0x3)}
	out = frameSink{}
	if n := dec.Process(&out, &frameReader{data: coded}); n != 1 || !bytes.Equal(out.b, []byte{0x21}) {
		t.Fatalf("3 codeword bytes: returned %d, wrote %#x, want 1 and 0x21", n, out.b)
	}
	out = frameSink{}
	if n := dec.Process(&out, &frameReader{data: []byte{refEncode(0x4)}}); n != 1 || !bytes.Equal(out.b, []byte{0x43}) {
		t.Fatalf("the 4th codeword byte: returned %d, wrote %#x, want 1 and 0x43", n, out.b)
	}
	out = frameSink{}
	dec.Process(&out, &frameReader{data: coded[:1]}) // one byte pending
	dec.Reset()
	if n := dec.Process(&out, &frameReader{data: []byte{refEncode(0x7), refEncode(0x8)}}); n != 1 || !bytes.Equal(out.b, []byte{0x87}) {
		t.Fatalf("after Reset: returned %d, wrote %#x, want 1 and 0x87", n, out.b)
	}
}

// limitedSink takes at most limit bytes and returns an error, with the count it took, for the rest, as io.Writer asks
// of a writer that cannot take all of p.
type limitedSink struct {
	b     []byte
	limit int
	quiet bool // return a nil error with the short count, like a ring with room for only part of p
}

func (s *limitedSink) Write(p []byte) (int, error) {
	room := s.limit - len(s.b)
	if room >= len(p) {
		s.b = append(s.b, p...)
		return len(p), nil
	}
	s.b = append(s.b, p[:room]...)
	if s.quiet {
		return room, nil
	}
	return room, errors.New("full")
}
func (s *limitedSink) Len() int { return len(s.b) }
func (s *limitedSink) Cap() int { return s.limit }

// TestFullDestination: when the destination takes only part of the output, Process stops and returns what was
// written, to the byte; the Decoder keeps the codeword pairs it could not write and decodes them first at the next call
// that brings data.
func TestFullDestination(t *testing.T) {
	{
		frame := testFrame(8)
		for limit := 0; limit <= 16; limit++ {
			sink := &limitedSink{limit: limit}
			if n := NewEncoder().Process(sink, &frameReader{data: frame}); n != limit || len(sink.b) != limit {
				t.Errorf("limit %d: Encoder returned %d and wrote %d, want %d", limit, n, len(sink.b), limit)
			}
		}
		var coded frameSink
		NewEncoder().Process(&coded, &frameReader{data: frame})
		for limit := 0; limit <= 8; limit++ {
			dec := NewDecoder()
			sink := &limitedSink{limit: limit}
			if n := dec.Process(sink, &frameReader{data: coded.b}); n != limit || !bytes.Equal(sink.b, frame[:limit]) {
				t.Errorf("limit %d: Decoder returned %d, wrote %#x, want %d bytes of the frame", limit, n, sink.b, limit)
			}
			// the pairs that did not fit come out first, in front of what the next call brings
			var rest frameSink
			dec.Process(&rest, &frameReader{data: coded.b[:2]})
			want := append(append([]byte(nil), frame[limit:]...), frame[0])
			if !bytes.Equal(rest.b, want) {
				t.Errorf("limit %d: next call wrote %#x, want %#x", limit, rest.b, want)
			}
		}
	}
}

// TestShortWriteWithoutError: a destination that takes only part of a write and returns a nil error (buffer.Writer
// allows it) is a full destination too; Process must not count the bytes it did not take.
func TestShortWriteWithoutError(t *testing.T) {
	frame := testFrame(8)
	for limit := 0; limit <= 16; limit++ {
		sink := &limitedSink{limit: limit, quiet: true}
		if n := NewEncoder().Process(sink, &frameReader{data: frame}); n != limit || len(sink.b) != limit {
			t.Errorf("limit %d: Encoder returned %d and wrote %d, want %d", limit, n, len(sink.b), limit)
		}
	}
	var coded frameSink
	NewEncoder().Process(&coded, &frameReader{data: frame})
	for limit := 0; limit <= 8; limit++ {
		sink := &limitedSink{limit: limit, quiet: true}
		if n := NewDecoder().Process(sink, &frameReader{data: coded.b}); n != limit || !bytes.Equal(sink.b, frame[:limit]) {
			t.Errorf("limit %d: Decoder returned %d, wrote %#x, want %d bytes of the frame", limit, n, sink.b, limit)
		}
	}
}

// halfFirstSink takes half of its first write and returns a nil error, then takes everything: a ring whose reader
// caught up. Process must still stop at the short write.
type halfFirstSink struct {
	b     []byte
	calls int
}

func (s *halfFirstSink) Write(p []byte) (int, error) {
	s.calls++
	if s.calls == 1 {
		p = p[:len(p)/2]
	}
	s.b = append(s.b, p...)
	return len(p), nil
}
func (s *halfFirstSink) Len() int { return len(s.b) }
func (s *halfFirstSink) Cap() int { return cap(s.b) }

// TestStopsAtShortWriteEvenWhenLaterWritesWouldFit: with more than one read's worth of input, a short first write
// ends Process; the rest of the input is not encoded or decoded into the gap.
func TestStopsAtShortWriteEvenWhenLaterWritesWouldFit(t *testing.T) {
	frame := testFrame(300)
	var enc halfFirstSink
	if n := NewEncoder().Process(&enc, &frameReader{data: frame}); n != 256 || len(enc.b) != 256 || enc.calls != 1 {
		t.Errorf("Encoder returned %d, wrote %d bytes in %d calls, want 256 in 1", n, len(enc.b), enc.calls)
	}
	var coded frameSink
	NewEncoder().Process(&coded, &frameReader{data: frame})
	var dec halfFirstSink
	if n := NewDecoder().Process(&dec, &frameReader{data: coded.b}); n != 64 || len(dec.b) != 64 || dec.calls != 1 {
		t.Errorf("Decoder returned %d, wrote %d bytes in %d calls, want 64 in 1", n, len(dec.b), dec.calls)
	}
}

// TestKeptPairsAreWrittenInBatches: after a failed write the Decoder keeps every codeword pair it could not write;
// the next call decodes those and the new chunk together, more pairs than its output buffer holds at once.
func TestKeptPairsAreWrittenInBatches(t *testing.T) {
	first, second := testFrame(100), testFrame(256)
	var coded1, coded2 frameSink
	NewEncoder().Process(&coded1, &frameReader{data: first})
	NewEncoder().Process(&coded2, &frameReader{data: second[:128]})
	dec := NewDecoder()
	if n := dec.Process(&limitedSink{limit: 0}, &frameReader{data: coded1.b}); n != 0 {
		t.Fatalf("a destination with no room: Decoder returned %d, want 0", n)
	}
	var out frameSink
	if n := dec.Process(&out, &frameReader{data: coded2.b}); n != 228 || !bytes.Equal(out.b, append(append([]byte(nil), first...), second[:128]...)) {
		t.Fatalf("Decoder returned %d, and the output is not the 100 kept bytes followed by the 128 new ones", n)
	}
	if out.writes < 2 {
		t.Errorf("228 bytes were written with %d Write call(s); the output buffer holds 128", out.writes)
	}
}

// xorshift is a fixed pseudo-random sequence, so the hash below is the same on every machine.
type xorshift uint64

func (x *xorshift) next() uint64 {
	*x ^= *x << 13
	*x ^= *x >> 7
	*x ^= *x << 17
	return uint64(*x)
}

// TestRandomFramesHash encodes 10,000 random frames of 0 to 300 bytes, decodes them clean and with one flipped bit in
// every 7th codeword, and hashes everything written; the hash is the one main produced before the Process loops were
// batched.
func TestRandomFramesHash(t *testing.T) {
	defer deadline(t)()
	rng := xorshift(0x9E3779B97F4A7C15)
	h := md5.New()
	enc, dec := NewEncoder(), NewDecoder()
	for i := 0; i < 10000; i++ {
		frame := make([]byte, rng.next()%301)
		for j := range frame {
			frame[j] = byte(rng.next())
		}
		var coded, clean, fixed frameSink
		enc.Process(&coded, &frameReader{data: frame})
		dec.Reset()
		dec.Process(&clean, &frameReader{data: coded.b})
		bad := append([]byte(nil), coded.b...)
		for k := 0; k < len(bad); k += 7 {
			bad[k] ^= 1 << (rng.next() % 7)
		}
		dec.Reset()
		dec.Process(&fixed, &frameReader{data: bad})
		if !bytes.Equal(clean.b, frame) || !bytes.Equal(fixed.b, frame) {
			t.Fatalf("frame %d (%d bytes) did not round-trip", i, len(frame))
		}
		h.Write(coded.b)
		h.Write(clean.b)
		h.Write(fixed.b)
	}
	if got := hex.EncodeToString(h.Sum(nil)); got != randomFramesHash {
		t.Errorf("hash of the outputs of 10,000 random frames is %s, want %s", got, randomFramesHash)
	}
}

const randomFramesHash = "073d3a5a9e489a9d1c8cba9e9383f544" // measured on main 1b10c87e

// lenReader reports a Len that is not the number of bytes it holds, as a stream may.
type lenReader struct {
	frameReader
	reported int
}

func (r *lenReader) Len() int { return r.reported }

// TestEncoderIgnoresWrongLen: the Encoder sizes its scratch by src.Len() when that is in 1..256; a Len that is 0,
// too small or too big changes the number of Write calls, never the output.
func TestEncoderIgnoresWrongLen(t *testing.T) {
	frame := testFrame(300)
	var want frameSink
	NewEncoder().Process(&want, &frameReader{data: frame})
	for _, reported := range []int{-5, 0, 1, 3, 255, 256, 257, 1 << 30} {
		var got frameSink
		n := NewEncoder().Process(&got, &lenReader{frameReader{data: frame}, reported})
		if n != 600 || !bytes.Equal(got.b, want.b) {
			t.Errorf("Len %d: returned %d, output equal to the reference: %v", reported, n, bytes.Equal(got.b, want.b))
		}
		if size := NewEncoder().Process(nil, &lenReader{frameReader{data: frame}, reported}); size != 600 {
			t.Errorf("Len %d: size query returned %d, want 600", reported, size)
		}
	}
}

// TestTwoBitErrorsDecodeToAWrongByteWithoutAnError pins the limit the Decoder documents: Hamming(7,4) corrects any
// single-bit error in a codeword; two bit errors in one codeword are decoded, as if they were a single error, to a
// wrong nibble, and Process reports nothing. Every one of the 21 two-bit patterns in either codeword of every byte
// does it. If this test fails, the Decoder gained a way to tell (an 8-bit code, an error report) and the Encoder and
// Decoder docs must say so.
func TestTwoBitErrorsDecodeToAWrongByteWithoutAnError(t *testing.T) {
	enc := NewEncoder()
	for b := 0; b < 256; b++ {
		var coded frameSink
		enc.Process(&coded, &frameReader{data: []byte{byte(b)}})
		for word := 0; word < 2; word++ {
			for i := 0; i < 7; i++ {
				for j := i + 1; j < 7; j++ {
					bad := append([]byte(nil), coded.b...)
					bad[word] ^= 1<<i | 1<<j
					var out frameSink
					n := NewDecoder().Process(&out, &frameReader{data: bad})
					if n != 1 || len(out.b) != 1 {
						t.Fatalf("byte %#x, codeword %d, bits %d and %d: Process returned %d and wrote %#x; it decodes without signalling", b, word, i, j, n, out.b)
					}
					if out.b[0] == byte(b) {
						t.Fatalf("byte %#x, codeword %d, bits %d and %d: decoded to the right byte; the documented limit no longer holds", b, word, i, j)
					}
				}
			}
		}
	}
}
