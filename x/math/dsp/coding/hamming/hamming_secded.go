package hamming

import (
	"math/bits"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Hamming(8,4) SECDED (single error correcting, double error detecting) is the Hamming(7,4) code of Encoder and
// Decoder with one more bit. Bits 0 to 6 of a codeword byte are the Hamming(7,4) codeword (the same bits Encoder
// writes), and bit 7 is the even parity of those seven bits, so the parity of the whole byte is always even.
//
// A decoder takes the syndrome s of bits 0 to 6 (0 for none, otherwise the 1-based position of the single bit that
// explains it) and the parity p of all eight bits:
//
//	s == 0, p even   no error
//	s != 0, p odd    one bit flipped, at position s: corrected
//	s == 0, p odd    the parity bit (bit 7) flipped: corrected, the data is intact
//	s != 0, p even   two bits flipped: detected, not correctable
//
// Every single-bit error is corrected and every two-bit error is detected. Three or more flipped bits are beyond
// the code: an odd number of flips looks like a single error and is "corrected" to a wrong value, an even number
// is detected or, when it forms another codeword, accepted.

// SECDEDStatus is what DecodeSECDED found in a codeword.
type SECDEDStatus uint8

const (
	// SECDEDValid means the codeword had no error.
	SECDEDValid SECDEDStatus = iota
	// SECDEDCorrected means one flipped bit was found and corrected (the data nibble is right).
	SECDEDCorrected
	// SECDEDUncorrectable means two bits are flipped: the error is detected, and the nibble returned holds the data
	// bits as received, which are wrong in at least one position or the parity is wrong in two.
	SECDEDUncorrectable
)

// EncodeSECDED returns the Hamming(8,4) codeword of the low four bits of nibble: the Hamming(7,4) codeword in bits 0
// to 6 and its even parity in bit 7.
func EncodeSECDED(nibble uint8) uint8 {
	var e Encoder
	cw := e.encodeNibble(nibble & 0x0F)
	return cw | uint8(bits.OnesCount8(cw)&1)<<7
}

// DecodeSECDED decodes one Hamming(8,4) codeword byte. It returns the data nibble and what it found: a valid
// codeword, a single-bit error that was corrected, or a double-bit error, which is detected and not corrected (the
// nibble is then the data bits as received).
func DecodeSECDED(codeword uint8) (nibble uint8, status SECDEDStatus) {
	body := codeword & 0x7F
	// The syndrome is the XOR of the 1-based positions of the set bits of the 7-bit word: 0 for a codeword, else the
	// position of the one flipped bit.
	var syndrome uint8
	for i := uint8(0); i < 7; i++ {
		if body>>i&1 != 0 {
			syndrome ^= i + 1
		}
	}
	oddParity := bits.OnesCount8(codeword)&1 != 0

	switch {
	case syndrome == 0 && !oddParity:
		status = SECDEDValid
	case syndrome == 0: // only the parity bit (bit 7) is wrong: the 7-bit word is intact
		status = SECDEDCorrected
	case oddParity: // one flipped bit of the 7-bit word, at position syndrome
		body ^= 1 << (syndrome - 1)
		status = SECDEDCorrected
	default: // an even number of flips with a non-zero syndrome: two
		status = SECDEDUncorrectable
	}
	// Data bits are at positions 3, 5, 6 and 7 (bits 2, 4, 5 and 6).
	nibble = body>>2&1 | body>>4&1<<1 | body>>5&1<<2 | body>>6&1<<3
	return nibble, status
}

// SECDEDEncoder implements Hamming(8,4) SECDED encoding at the byte level, as Encoder does for Hamming(7,4): each
// input byte produces two codeword bytes, the low nibble's first. It implements chain.Processor[byte, byte]. It
// keeps no state.
type SECDEDEncoder struct{}

// NewSECDEDEncoder creates a new Hamming(8,4) SECDED encoder.
func NewSECDEDEncoder() *SECDEDEncoder { return &SECDEDEncoder{} }

// Process encodes src to Hamming(8,4) codeword bytes in dst: two bytes per input byte. If dst is nil it returns the
// number of bytes it would write. If dst takes less than all of the output, Process stops and returns the number of
// bytes written.
func (h *SECDEDEncoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	size := src.Len()
	if size <= 0 || size > chunk {
		size = chunk
	}
	scratch := make([]byte, 3*size)
	in, out := scratch[:size], scratch[size:]

	if dst == nil {
		return countRemaining(src, in) * 2
	}

	totalWritten := 0
	for {
		n, err := src.Read(in)
		if n > 0 {
			for i, b := range in[:n] {
				out[2*i] = EncodeSECDED(b & 0x0F)
				out[2*i+1] = EncodeSECDED(b >> 4)
			}
			written, writeErr := dst.Write(out[:2*n])
			totalWritten += written
			if writeErr != nil || written < 2*n {
				return totalWritten
			}
		}
		if err != nil {
			return totalWritten
		}
	}
}

// Reset implements chain.Processor; the encoder has no state.
func (h *SECDEDEncoder) Reset() {}

// SECDEDDecoder implements Hamming(8,4) SECDED decoding at the byte level: two codeword bytes make one output byte,
// the first byte's nibble the low one. It implements chain.Processor[byte, byte].
//
// Every codeword byte produces a nibble, so the output length is always half the input length. A codeword with a
// single-bit error is corrected and counted by Corrected. A codeword with a double-bit error is counted by
// Uncorrectable, and its nibble is the data bits as received (wrong, and not otherwise marked): a caller that cannot
// accept that checks Uncorrectable after Process, or decodes with DecodeSECDED, which reports each codeword.
//
// The counters count codewords since NewSECDEDDecoder or the last Reset, which clears them. A SECDEDDecoder keeps
// state and is not for concurrent use.
type SECDEDDecoder struct {
	// A codeword byte kept until its pair arrives, or the pairs dst did not take.
	buffer      []byte
	combinedBuf []byte
	srcBuf      [chunk]byte
	outBuf      [chunk / 2]byte
	statBuf     [chunk / 2]uint8 // for each output byte, the low nibble's status and the high nibble's status << 2

	corrected     int
	uncorrectable int
}

// NewSECDEDDecoder creates a new Hamming(8,4) SECDED decoder.
func NewSECDEDDecoder() *SECDEDDecoder { return &SECDEDDecoder{} }

// Corrected returns the number of codewords decoded with a single-bit error corrected (including a flipped parity
// bit) since creation or the last Reset.
func (h *SECDEDDecoder) Corrected() int { return h.corrected }

// Uncorrectable returns the number of codewords decoded with a double-bit error detected since creation or the last
// Reset.
func (h *SECDEDDecoder) Uncorrectable() int { return h.uncorrectable }

// Process decodes Hamming(8,4) codeword bytes from src into data bytes in dst. If dst is nil it returns the number
// of bytes it would write and decodes nothing. If dst takes less than all of the output, Process stops and returns the
// number of bytes written; the codewords not written are kept for the next call. An odd last codeword byte is kept
// for the next call too.
func (h *SECDEDDecoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	if dst == nil {
		return (len(h.buffer) + countRemaining(src, h.srcBuf[:])) / 2
	}

	totalWritten := 0
	for {
		n, err := src.Read(h.srcBuf[:])
		if n > 0 {
			written, done := h.decodeChunk(dst, h.srcBuf[:n])
			totalWritten += written
			if done {
				return totalWritten
			}
		}
		if err != nil {
			return totalWritten
		}
	}
}

// decodeChunk is Decoder.decodeChunk for SECDED codewords. It counts the codewords dst took, so a codeword kept for
// the next call is not counted twice.
func (h *SECDEDDecoder) decodeChunk(dst buffer.Writer[byte], in []byte) (written int, stopped bool) {
	combinedSize := len(h.buffer) + len(in)
	if cap(h.combinedBuf) < combinedSize {
		h.combinedBuf = make([]byte, combinedSize, combinedSize*2)
	}
	combined := h.combinedBuf[:combinedSize]
	copy(combined, h.buffer)
	copy(combined[len(h.buffer):], in)
	h.buffer = h.buffer[:0]

	done := 0
	for done+2 <= len(combined) {
		pairs := min((len(combined)-done)/2, len(h.outBuf))
		for i := range pairs {
			low, ls := DecodeSECDED(combined[done+2*i])
			high, hs := DecodeSECDED(combined[done+2*i+1])
			h.outBuf[i] = low | high<<4
			h.statBuf[i] = uint8(ls) | uint8(hs)<<2
		}
		n, err := dst.Write(h.outBuf[:pairs])
		written += n
		for _, st := range h.statBuf[:min(n, pairs)] {
			h.count(SECDEDStatus(st & 3))
			h.count(SECDEDStatus(st >> 2))
		}
		if err != nil || n < pairs {
			h.buffer = append(h.buffer, combined[done+2*n:]...)
			return written, true
		}
		done += 2 * pairs
	}

	h.buffer = append(h.buffer, combined[done:]...)
	return written, false
}

func (h *SECDEDDecoder) count(s SECDEDStatus) {
	switch s {
	case SECDEDCorrected:
		h.corrected++
	case SECDEDUncorrectable:
		h.uncorrectable++
	}
}

// Reset drops the kept codeword bytes and clears the Corrected and Uncorrectable counters. Reset implements
// chain.Processor.
func (h *SECDEDDecoder) Reset() {
	h.buffer = h.buffer[:0]
	h.combinedBuf = h.combinedBuf[:0]
	h.corrected, h.uncorrectable = 0, 0
}

// Compile-time interface checks.
var (
	_ chain.Processor[byte, byte] = (*SECDEDEncoder)(nil)
	_ chain.Processor[byte, byte] = (*SECDEDDecoder)(nil)
)
