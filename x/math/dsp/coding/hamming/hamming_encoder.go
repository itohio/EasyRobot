package hamming

import (
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Encoder implements Hamming(7,4) encoding at the byte level.
// It implements the chain.Processor[byte, byte] interface for composability.
// Hamming(7,4) encodes 4 data bits into 7 bits (4 data + 3 parity).
// The code corrects any single-bit error in a codeword; it cannot detect two or more
// (see Decoder). Bit 7 of each output byte is always 0.
// Encodes data by processing bytes as nibbles (4-bit chunks).
// Each input byte (2 nibbles) produces 2 output bytes (each 7-bit codeword in a byte).
type Encoder struct {
}

// NewEncoder creates a new Hamming(7,4) encoder.
func NewEncoder() *Encoder {
	return &Encoder{}
}

// encodeNibble encodes a 4-bit nibble into a 7-bit Hamming codeword.
// The nibble contains data bits, and we calculate 3 parity bits.
// Hamming(7,4) uses positions 1, 2, 4 for parity (1-indexed).
// Data bits go in positions 3, 5, 6, 7 (1-indexed).
// Returns the encoded 7-bit value (bits 0-6, bit 7 is unused).
func (h *Encoder) encodeNibble(nibble uint8) uint8 {
	// Extract 4 data bits from nibble
	d1 := (nibble >> 0) & 1 // Data bit 1 (goes to position 3, 0-indexed: 2)
	d2 := (nibble >> 1) & 1 // Data bit 2 (goes to position 5, 0-indexed: 4)
	d3 := (nibble >> 2) & 1 // Data bit 3 (goes to position 6, 0-indexed: 5)
	d4 := (nibble >> 3) & 1 // Data bit 4 (goes to position 7, 0-indexed: 6)

	// Calculate parity bits (1-indexed positions):
	// P1 (position 1, 0-indexed: 0): covers positions 1, 3, 5, 7 → bits 0, 2, 4, 6
	p1 := d1 ^ d2 ^ d4
	// P2 (position 2, 0-indexed: 1): covers positions 2, 3, 6, 7 → bits 1, 2, 5, 6
	p2 := d1 ^ d3 ^ d4
	// P4 (position 4, 0-indexed: 3): covers positions 4, 5, 6, 7 → bits 3, 4, 5, 6
	p4 := d2 ^ d3 ^ d4

	// Build 7-bit codeword (0-indexed):
	// Position 0 (P1), 1 (P2), 2 (d1), 3 (P4), 4 (d2), 5 (d3), 6 (d4)
	var codeword uint8
	codeword |= (p1 << 0) // Position 0: P1
	codeword |= (p2 << 1) // Position 1: P2
	codeword |= (d1 << 2) // Position 2: d1
	codeword |= (p4 << 3) // Position 3: P4
	codeword |= (d2 << 4) // Position 4: d2
	codeword |= (d3 << 5) // Position 5: d3
	codeword |= (d4 << 6) // Position 6: d4

	return codeword
}

// chunk is the most input bytes a Process call reads at a time.
const chunk = 256

// countRemaining reads src to its end through buf and returns how many elements it held.
func countRemaining(src buffer.Reader[byte], buf []byte) int {
	total := 0
	for {
		n, err := src.Read(buf)
		total += n
		if err != nil {
			return total
		}
	}
}

// Process processes input bytes to Hamming-encoded bytes.
// Reads from buffer.Reader[byte] and writes to buffer.Writer[byte].
// Processes bytes as nibbles (4-bit chunks), encoding each nibble to 7 bits.
// If dst is nil, calculates and returns the theoretical maximum output size.
// Process implements chain.Processor[byte, byte] interface.
func (h *Encoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	// The output of each read of up to 256 bytes is written with one Write call. If dst takes less than all of it,
	// Process stops and returns the number of bytes written.

	// One slice for the bytes read and the codewords made from them; it is heap allocated once per call
	// because it is passed to the interfaces src and dst, and sized to the input when src knows it.
	size := src.Len()
	if size <= 0 || size > chunk {
		size = chunk
	}
	scratch := make([]byte, 3*size)
	in, out := scratch[:size], scratch[size:]

	// If dst is nil, calculate and return size
	if dst == nil {
		// Each byte = 2 nibbles, each nibble = 7 bits stored in 1 byte
		// So 1 input byte → 2 output bytes
		return countRemaining(src, in) * 2
	}

	totalWritten := 0
	for {
		n, err := src.Read(in)
		if n > 0 {
			// Each 7-bit codeword is stored in a byte (bit 7 unused): the low nibble's first, then the high nibble's.
			for i, b := range in[:n] {
				out[2*i] = h.encodeNibble(b & 0x0F)
				out[2*i+1] = h.encodeNibble(b >> 4)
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

// Reset resets the encoder state.
// Reset implements chain.Processor interface.
func (h *Encoder) Reset() {
	// No state to reset (stateless)
}

// Verify interface compliance
var _ chain.Processor[byte, byte] = (*Encoder)(nil)

