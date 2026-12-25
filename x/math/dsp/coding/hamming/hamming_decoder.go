package hamming

import (
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Decoder implements Hamming(7,4) decoding at the byte level.
// It implements the chain.Processor[byte, byte] interface for composability.
// It corrects any single-bit error in a 7-bit codeword. Two or more bit errors in a
// codeword decode to a wrong value without an error: Hamming(7,4) cannot tell them
// from a single error, and Process reports nothing. Bit 7 of each codeword byte is not
// part of the code and is ignored.
// Decodes data by processing 7-bit codewords back to 4-bit nibbles.
// Each 2 input bytes (2 codewords) produce 1 output byte (2 nibbles).
type Decoder struct {
	// Buffer for partial codewords (less than 2 bytes = 2 codewords)
	buffer []byte
	// Reusable buffer for combining buffer + src (avoids allocations in hot path)
	combinedBuf []byte
	// Bytes read from src, and the decoded bytes written to dst, one read at a time. Kept here so that
	// Process allocates nothing; a Decoder keeps state and is not for concurrent use.
	srcBuf [chunk]byte
	outBuf [chunk / 2]byte
}

// NewDecoder creates a new Hamming(7,4) decoder.
func NewDecoder() *Decoder {
	return &Decoder{}
}

// decodeCodeword decodes a 7-bit Hamming codeword to a 4-bit nibble.
// Corrects any single-bit error; two or more bit errors decode to a wrong nibble.
// Returns the decoded nibble and a boolean indicating if an error was corrected.
func (h *Decoder) decodeCodeword(codeword uint8) (uint8, bool) {
	// Extract bits (0-indexed positions)
	// Position 0: P1, 1: P2, 2: D1, 3: P4, 4: D2, 5: D3, 6: D4
	p1 := (codeword >> 0) & 1
	p2 := (codeword >> 1) & 1
	d1 := (codeword >> 2) & 1
	p4 := (codeword >> 3) & 1
	d2 := (codeword >> 4) & 1
	d3 := (codeword >> 5) & 1
	d4 := (codeword >> 6) & 1

	// Recalculate parity bits to check for errors
	// P1 should equal: d1 ^ d2 ^ d4
	checkP1 := d1 ^ d2 ^ d4
	// P2 should equal: d1 ^ d3 ^ d4
	checkP2 := d1 ^ d3 ^ d4
	// P4 should equal: d2 ^ d3 ^ d4
	checkP4 := d2 ^ d3 ^ d4

	// Calculate syndrome (1-indexed error position)
	// Syndrome bits: S1, S2, S4 (corresponding to parity positions)
	s1 := p1 ^ checkP1
	s2 := p2 ^ checkP2
	s4 := p4 ^ checkP4

	// Syndrome value (1-indexed position)
	syndrome := (s1 << 0) | (s2 << 1) | (s4 << 2)

	// If syndrome is 0, no error
	// If syndrome is non-zero, it indicates the error position (1-indexed)
	errorCorrected := false
	if syndrome != 0 {
		// Convert 1-indexed to 0-indexed
		errorPos := syndrome - 1
		// Flip the bit at error position
		codeword ^= (1 << errorPos)
		errorCorrected = true

		// Re-extract data bits after correction
		d1 = (codeword >> 2) & 1
		d2 = (codeword >> 4) & 1
		d3 = (codeword >> 5) & 1
		d4 = (codeword >> 6) & 1
	}

	// Reconstruct nibble from data bits
	nibble := (d1 << 0) | (d2 << 1) | (d3 << 2) | (d4 << 3)

	return nibble, errorCorrected
}

// Process processes Hamming-encoded bytes to original data bytes.
// Reads from buffer.Reader[byte] and writes to buffer.Writer[byte].
// Processes pairs of bytes (2 codewords) to produce 1 output byte (2 nibbles).
// If dst is nil, calculates and returns the theoretical maximum output size.
// Process implements chain.Processor[byte, byte] interface.
func (h *Decoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	// The output of each read of up to 256 bytes is written with one Write call. If dst takes less than all of it,
	// Process stops and returns the number of bytes written; the codewords not written are kept for the next call.

	// If dst is nil, calculate and return size
	if dst == nil {
		// Each 2 input bytes (2 codewords) → 1 output byte (2 nibbles)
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

// decodeChunk decodes the kept codeword bytes followed by in, writing the decoded bytes in batches that fit
// h.outBuf, and keeps an odd last byte, or the pairs dst did not take, in h.buffer. It returns the number of bytes
// written and whether dst stopped taking them.
func (h *Decoder) decodeChunk(dst buffer.Writer[byte], in []byte) (written int, stopped bool) {
	// Combine buffered data with new chunk
	combinedSize := len(h.buffer) + len(in)
	if cap(h.combinedBuf) < combinedSize {
		// Grow buffer with some extra capacity
		h.combinedBuf = make([]byte, combinedSize, combinedSize*2)
	}
	combined := h.combinedBuf[:combinedSize]
	copy(combined, h.buffer)
	copy(combined[len(h.buffer):], in)

	// Clear buffer (we'll rebuild it with any remaining partial pair)
	h.buffer = h.buffer[:0]

	// Process complete pairs (2 bytes = 2 codewords → 1 output byte)
	done := 0
	for done+2 <= len(combined) {
		pairs := min((len(combined)-done)/2, len(h.outBuf))
		for i := range pairs {
			low, _ := h.decodeCodeword(combined[done+2*i])
			high, _ := h.decodeCodeword(combined[done+2*i+1])
			h.outBuf[i] = low | high<<4
		}
		n, err := dst.Write(h.outBuf[:pairs])
		written += n
		if err != nil || n < pairs {
			// Write failed, save the codewords not written to the buffer
			h.buffer = append(h.buffer, combined[done+2*n:]...)
			return written, true
		}
		done += 2 * pairs
	}

	// Save any remaining partial pair to buffer (at most 1 byte)
	h.buffer = append(h.buffer, combined[done:]...)
	return written, false
}

// Reset resets the decoder state.
// Reset implements chain.Processor interface.
func (h *Decoder) Reset() {
	h.buffer = h.buffer[:0]           // Clear buffer but keep capacity
	h.combinedBuf = h.combinedBuf[:0] // Clear combined buffer but keep capacity
}

// Verify interface compliance
var _ chain.Processor[byte, byte] = (*Decoder)(nil)

