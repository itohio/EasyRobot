package manchester

import (
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Decoder handles Manchester line coding decoding.
// Decodes Manchester-encoded bytes back to original bytes.
// Implements chain.Processor[byte, byte] - reads bytes, writes bytes (2 bytes -> 1 byte)
type Decoder struct {
	// IEEE 802.3 variant: if true, 0 = high-to-low (10), 1 = low-to-high (01)
	ieee8023 bool
	// Lookup table reference (16 bytes)
	decodeTable *[16]byte
	// Bit alignment offset (0-7) for handling misaligned signals
	bitOffset int
	// State for handling partial bytes across Process calls
	currentByte byte
	bitPos      int // Current bit position (0-7, -1 means no partial byte)
}

// NewDecoder creates a new Manchester decoder with standard encoding.
// Standard: 0 = 01, 1 = 10
func NewDecoder() *Decoder {
	return &Decoder{
		ieee8023:    false,
		decodeTable: &decodeTable4Std,
		bitOffset:   0,
		bitPos:      7, // Start at MSB
	}
}

// NewDecoderIEEE8023 creates a new Manchester decoder with IEEE 802.3 encoding.
// IEEE 802.3: 0 = 10, 1 = 01
func NewDecoderIEEE8023() *Decoder {
	return &Decoder{
		ieee8023:    true,
		decodeTable: &decodeTable4IEEE,
		bitOffset:   0,
		bitPos:      7, // Start at MSB
	}
}

// SetBitOffset sets the bit alignment offset for misaligned signals.
// Offset range: 0-7 bits. This allows decoding when the signal doesn't start
// at a byte boundary. The offset is applied to the input stream before decoding.
//
// How Misalignment Works:
//
// Manchester encoding guarantees a transition in the middle of each bit period,
// which helps with clock recovery. However, if decoding starts at the wrong bit
// position (misaligned), the decoder may interpret Manchester symbols incorrectly.
//
// Example of misalignment:
//   - Correct alignment: [01][10][01][10]... (Manchester symbols)
//   - Misaligned by 1 bit: [1][01][10][01]... (starts in middle of symbol)
//
// The bitOffset parameter tells the decoder to skip the first N bits before
// starting to decode Manchester symbols. This is useful when:
//  1. The signal stream doesn't start at a byte boundary
//  2. Clock recovery has identified the correct symbol boundary
//  3. Processing partial byte streams
//
// Note: For best results, use clock recovery/synchronization to find the correct
// symbol boundary before decoding. The bitOffset is a simple mechanism for
// handling known misalignments.
func (m *Decoder) SetBitOffset(offset int) {
	if offset < 0 || offset > 7 {
		offset = 0
	}
	m.bitOffset = offset
}

// Process processes Manchester-encoded bytes to original bytes.
// Each 2 input bytes produce 1 output byte (2 bytes -> 1 byte).
// Reads from buffer.Reader[byte] and writes to buffer.Writer[byte].
// Decodes and writes bytes as soon as pairs of input bytes are available.
// If dst is nil, calculates and returns the theoretical maximum output size.
// Process implements chain.Processor[byte, byte] interface
func (m *Decoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	// One array for reading chunks and for the decoded bytes of a chunk; it is heap allocated once per call
	// because it is passed to the interfaces src and dst.
	// Manchester: 2 input bytes -> 1 output byte, so 16 input bytes = 8 output bytes
	var scratch [16 + 128]byte
	srcBuf, dstBuf := scratch[:16], scratch[16:]
	totalRead := 0
	totalWritten := 0
	var readErr error

	// If dst is nil, calculate and return size
	if dst == nil {
		for readErr == nil {
			n, err := src.Read(srcBuf[:])
			if n == 0 {
				if err == io.EOF {
					break
				}
				if err != nil {
					break
				}
				continue
			}
			totalRead += n
			if err == io.EOF {
				break
			}
			if err != nil {
				break
			}
		}
		return (totalRead + 1) / 2
	}

	// Process incrementally - write decoded bytes as soon as we have pairs of input bytes
	for readErr == nil {
		n, err := src.Read(srcBuf[:])
		if n == 0 {
			if err == io.EOF {
				break
			}
			if err != nil {
				break
			}
			continue
		}

		totalRead += n

		// Process the input bytes and write decoded bytes immediately
		written, stopped := m.processBytes(dst, srcBuf[:n], dstBuf)
		totalWritten += written
		if stopped {
			return totalWritten
		}

		if err == io.EOF {
			break
		}
		if err != nil {
			break
		}
	}

	return totalWritten
}

// processBytes processes a slice of input bytes and writes decoded bytes to dst, through dstBuf.
// Returns the number of bytes dst took and whether it stopped taking them.
func (m *Decoder) processBytes(dst buffer.Writer[byte], src, dstBuf []byte) (int, bool) {
	if len(src) == 0 {
		return 0, false
	}

	dstIdx := 0
	srcIdx := 0

	// Handle bit offset for misaligned signals (only on first call)
	if m.bitOffset > 0 && m.bitPos == 7 {
		srcIdx, dstIdx, m.currentByte, m.bitPos = m.decodeWithBitOffset(dstBuf, src, srcIdx, dstIdx, m.currentByte, m.bitPos)
		if dstIdx >= len(dstBuf) {
			// Write what we have
			return writeAll(dst, dstBuf[:dstIdx])
		}
	}

	// Fast path: process bytes when aligned (bitOffset == 0 and no partial byte)
	if m.bitOffset == 0 && m.bitPos == 7 {
		srcIdx, dstIdx = m.decodeFastPath(dstBuf, src, srcIdx, dstIdx)
		if dstIdx >= len(dstBuf) {
			// Write what we have
			return writeAll(dst, dstBuf[:dstIdx])
		}
	}

	// Continue with remaining bytes using lookup table
	srcIdx, dstIdx, m.currentByte, m.bitPos = m.decodeRemaining(dstBuf, src, srcIdx, dstIdx, m.currentByte, m.bitPos)

	// Write output buffer
	return writeAll(dst, dstBuf[:dstIdx])
}

// writeAll writes p to dst; it returns what dst took and whether that was less than all of p.
func writeAll(dst buffer.Writer[byte], p []byte) (int, bool) {
	if len(p) == 0 {
		return 0, false
	}
	n, err := dst.Write(p)
	return n, err != nil || n < len(p)
}

// decodeWithBitOffset handles decoding with bit alignment offset for misaligned signals.
func (m *Decoder) decodeWithBitOffset(dst, src []byte, srcIdx, dstIdx int, currentByte byte, bitPos int) (int, int, byte, int) {
	if srcIdx >= len(src) {
		return srcIdx, dstIdx, currentByte, bitPos
	}

	firstByte := src[srcIdx]
	srcIdx++
	bitOffset := m.bitOffset

	// Pre-compute shift amounts to avoid uint() casts in hot path
	shift7 := uint(7)
	shift6 := uint(6)

	for bitOffset < 8 && srcIdx <= len(src) {
		if bitOffset+1 >= 8 {
			// Need to get second bit from next byte
			if srcIdx >= len(src) {
				break
			}
			bit1 := (firstByte >> (shift7 - uint(bitOffset))) & 1
			bit2 := (src[srcIdx] >> shift7) & 1
			bitOffset = 0
			firstByte = src[srcIdx]
			srcIdx++

			decodedBit := m.decodeManchesterSymbol(bit1, bit2)
			if decodedBit != 0xFF {
				currentByte |= (decodedBit << uint(bitPos))
				bitPos--
				if bitPos < 0 {
					if dstIdx < len(dst) {
						dst[dstIdx] = currentByte
						dstIdx++
					}
					currentByte = 0
					bitPos = 7
					if dstIdx >= len(dst) {
						return srcIdx, dstIdx, currentByte, bitPos
					}
				}
			}
		} else {
			bit1 := (firstByte >> (shift7 - uint(bitOffset))) & 1
			bit2 := (firstByte >> (shift6 - uint(bitOffset))) & 1
			bitOffset += 2

			decodedBit := m.decodeManchesterSymbol(bit1, bit2)
			if decodedBit != 0xFF {
				currentByte |= (decodedBit << uint(bitPos))
				bitPos--
				if bitPos < 0 {
					if dstIdx < len(dst) {
						dst[dstIdx] = currentByte
						dstIdx++
					}
					currentByte = 0
					bitPos = 7
					if dstIdx >= len(dst) {
						return srcIdx, dstIdx, currentByte, bitPos
					}
				}
			}
		}
	}

	return srcIdx, dstIdx, currentByte, bitPos
}

// decodeFastPath processes aligned bytes efficiently (2 input bytes -> 1 output byte).
func (m *Decoder) decodeFastPath(dst, src []byte, srcIdx, dstIdx int) (int, int) {
	for srcIdx+1 < len(src) && dstIdx < len(dst) {
		// Decode 2 input bytes (8 Manchester symbols) -> 1 output byte
		b0 := src[srcIdx]
		b1 := src[srcIdx+1]
		srcIdx += 2

		// Decode b0: high 4 bits -> 2 bits, low 4 bits -> 2 bits = 4 bits total
		high4 := (b0 >> 4) & 0x0F
		decodedHigh := m.decodeTable[high4] // 2 bits in positions [1:0]
		low4 := b0 & 0x0F
		decodedLow := m.decodeTable[low4] // 2 bits in positions [1:0]

		// Pack: decodedHigh[1:0] at [7:6], decodedLow[1:0] at [5:4]
		decoded0 := (decodedHigh << 6) | (decodedLow << 4)

		// Decode b1: high 4 bits -> 2 bits, low 4 bits -> 2 bits = 4 bits total
		high4 = (b1 >> 4) & 0x0F
		decodedHigh = m.decodeTable[high4]
		low4 = b1 & 0x0F
		decodedLow = m.decodeTable[low4]

		// Pack: decodedHigh[1:0] at [3:2], decodedLow[1:0] at [1:0]
		decoded1 := (decodedHigh << 2) | decodedLow

		// Combine: decoded0[7:4] | decoded1[3:0] -> output byte
		outputByte := (decoded0 & 0xF0) | (decoded1 & 0x0F)
		dst[dstIdx] = outputByte
		dstIdx++
		if dstIdx >= len(dst) {
			return srcIdx, dstIdx
		}
	}

	return srcIdx, dstIdx
}

// decodeRemaining processes remaining bytes using lookup table with bit packing.
func (m *Decoder) decodeRemaining(dst, src []byte, srcIdx, dstIdx int, currentByte byte, bitPos int) (int, int, byte, int) {
	// Pre-compute shift amount to avoid uint() casts in hot path
	shift3 := uint(3)

	for srcIdx < len(src) && dstIdx < len(dst) {
		b := src[srcIdx]
		srcIdx++

		// Decode high 4 bits (2 Manchester symbols) -> 2 bits
		high4 := (b >> 4) & 0x0F
		decodedHigh := m.decodeTable[high4] // 2 bits in positions [1:0]

		// Decode low 4 bits (2 Manchester symbols) -> 2 bits
		low4 := b & 0x0F
		decodedLow := m.decodeTable[low4] // 2 bits in positions [1:0]

		// Pack 4 decoded bits: decodedHigh[1:0] | decodedLow[1:0]
		decodedBits := (decodedHigh << 2) | decodedLow // 4 bits in positions [3:0]

		// Add to current output byte (unroll loop to avoid uint() casts)
		// Bit 3
		decodedBit := (decodedBits >> shift3) & 1
		currentByte |= (decodedBit << uint(bitPos))
		bitPos--
		if bitPos < 0 {
			dst[dstIdx] = currentByte
			dstIdx++
			currentByte = 0
			bitPos = 7
			if dstIdx >= len(dst) {
				return srcIdx, dstIdx, currentByte, bitPos
			}
		}

		// Bit 2
		decodedBit = (decodedBits >> 2) & 1
		currentByte |= (decodedBit << uint(bitPos))
		bitPos--
		if bitPos < 0 {
			dst[dstIdx] = currentByte
			dstIdx++
			currentByte = 0
			bitPos = 7
			if dstIdx >= len(dst) {
				return srcIdx, dstIdx, currentByte, bitPos
			}
		}

		// Bit 1
		decodedBit = (decodedBits >> 1) & 1
		currentByte |= (decodedBit << uint(bitPos))
		bitPos--
		if bitPos < 0 {
			dst[dstIdx] = currentByte
			dstIdx++
			currentByte = 0
			bitPos = 7
			if dstIdx >= len(dst) {
				return srcIdx, dstIdx, currentByte, bitPos
			}
		}

		// Bit 0
		decodedBit = decodedBits & 1
		currentByte |= (decodedBit << uint(bitPos))
		bitPos--
		if bitPos < 0 {
			dst[dstIdx] = currentByte
			dstIdx++
			currentByte = 0
			bitPos = 7
			if dstIdx >= len(dst) {
				return srcIdx, dstIdx, currentByte, bitPos
			}
		}
	}

	return srcIdx, dstIdx, currentByte, bitPos
}

// decodeManchesterSymbol decodes a 2-bit Manchester symbol to a single bit.
// Returns 0xFF for invalid symbols (00 or 11).
// Used for misaligned signals where we can't use the lookup table.
func (m *Decoder) decodeManchesterSymbol(bit1, bit2 byte) byte {
	// Check if valid Manchester symbol (must be 01 or 10, not 00 or 11)
	if bit1 == bit2 {
		return 0xFF // Invalid symbol
	}

	if m.ieee8023 {
		// IEEE 802.3: 10 = 0, 01 = 1
		// bit1=1, bit2=0 -> 0
		// bit1=0, bit2=1 -> 1
		return bit2
	} else {
		// Standard: 01 = 0, 10 = 1
		// bit1=0, bit2=1 -> 0
		// bit1=1, bit2=0 -> 1
		return bit1
	}
}

// Reset resets the decoder state.
// Reset implements chain.Processor interface
func (m *Decoder) Reset() {
	m.bitOffset = 0
	m.currentByte = 0
	m.bitPos = 7 // Reset to MSB
}

// Ensure Decoder implements chain.Processor[byte, byte]
var _ chain.Processor[byte, byte] = (*Decoder)(nil)
