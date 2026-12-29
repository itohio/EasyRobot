package four5b

import (
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/scratch"
)

// Decoder implements 4b/5b decoding.
// It implements the chain.Processor[byte, byte] interface for composability.
// 4b/5b decodes 5-bit symbols back to 4-bit nibbles.
// Each 2 input bytes (2 symbols, 10 bits) produce 1 output byte (2 nibbles).
// Input size: output_size * 2 (2 bytes per output byte)
//
// Invalid symbols are skipped: a pair of input bytes in which either 5-bit symbol (the low 5 bits of the byte) is not
// one of the 16 data symbols, such as an Idle, J, K, T, R, S, Q or H control symbol, produces no output byte and
// Process reports nothing, so the decoded stream is shorter than the data sent. Errors counts the invalid symbols, so
// a caller can see that a link is losing data.
type Decoder struct {
	// Scratch kept between calls so that Process allocates nothing once warm: the bytes read and the bytes
	// made from them. A Decoder keeps state and is not for concurrent use.
	srcBuf      [256]byte
	outBuf      []byte
	decodeTable [32]byte // Lookup table for 5-bit to 4-bit mapping
	buffer      []byte   // Buffer for partial symbols
	errors      int      // Invalid symbols seen while decoding
}

// Build 4b/5b reverse lookup table (5-bit -> 4-bit)
func buildDecodeTable() [32]byte {
	var table [32]byte
	// Initialize with invalid marker (0xFF)
	for i := range table {
		table[i] = 0xFF
	}
	// Fill valid mappings
	for nibble := byte(0); nibble < 16; nibble++ {
		symbol := encodeTable[nibble]
		table[symbol] = nibble
	}
	return table
}

var decodeTable = buildDecodeTable()

// NewDecoder creates a new 4b/5b decoder.
func NewDecoder() *Decoder {
	return &Decoder{
		decodeTable: decodeTable,
	}
}

// Errors returns the number of invalid 5-bit symbols the decoder has skipped since NewDecoder or the last Reset. A
// symbol is invalid when it is not one of the 16 data symbols. Both symbols of a skipped pair are examined, so a pair
// with two invalid symbols counts 2. Only Process with a destination decodes and counts: a size query (dst nil) does
// not.
func (f *Decoder) Errors() int { return f.errors }

// Process processes 4b/5b-encoded bytes to original data bytes.
// Reads from buffer.Reader[byte] and writes to buffer.Writer[byte].
// Each 2 input bytes (2 symbols) produce 1 output byte (2 nibbles).
// If dst is nil, calculates and returns the theoretical maximum output size.
// Process implements chain.Processor[byte, byte] interface.
func (f *Decoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	totalWritten := 0
	var readErr error

	// If dst is nil, calculate and return size
	if dst == nil {
		totalRead := len(f.buffer)
		for readErr == nil {
			read, err := src.Read(f.srcBuf[:])
			if read == 0 {
				if err == io.EOF {
					break
				}
				if err != nil {
					break
				}
				continue
			}
			totalRead += read
			if err == io.EOF {
				break
			}
			if err != nil {
				break
			}
		}
		// Each 2 input bytes produce 1 output byte
		return totalRead / 2
	}

	// Process bytes incrementally
	for readErr == nil {
		read, err := src.Read(f.srcBuf[:])
		if read == 0 {
			if err == io.EOF {
				break
			}
			if err != nil {
				break
			}
			continue
		}

		// Combine buffered data with new chunk
		combinedSize := len(f.buffer) + read
		if cap(f.buffer) < combinedSize {
			combined := make([]byte, combinedSize, combinedSize*2)
			copy(combined, f.buffer)
			copy(combined[len(f.buffer):], f.srcBuf[:read])
			f.buffer = combined
		} else {
			// Reuse buffer capacity
			oldLen := len(f.buffer)
			f.buffer = f.buffer[:combinedSize]
			copy(f.buffer[oldLen:], f.srcBuf[:read])
		}

		// Process complete pairs (2 bytes = 2 symbols -> 1 output byte)
		processedIdx := 0
		decodedBuf := scratch.Bytes(&f.outBuf, len(f.buffer)/2)
		decodedIdx := 0

		for processedIdx+2 <= len(f.buffer) {
			// Get two 5-bit symbols
			symbol1 := f.buffer[processedIdx] & 0x1F // Lower 5 bits
			symbol2 := f.buffer[processedIdx+1] & 0x1F

			// Decode symbols to nibbles
			nibble1 := f.decodeTable[symbol1]
			nibble2 := f.decodeTable[symbol2]

			// Check for invalid symbols
			if nibble1 == 0xFF || nibble2 == 0xFF {
				// Invalid symbol - skip this pair, and count the invalid symbols of it
				if nibble1 == 0xFF {
					f.errors++
				}
				if nibble2 == 0xFF {
					f.errors++
				}
				processedIdx += 2
				continue
			}

			// Combine nibbles into byte
			outputByte := nibble1 | (nibble2 << 4)

			if decodedIdx < len(decodedBuf) {
				decodedBuf[decodedIdx] = outputByte
				decodedIdx++
			}
			processedIdx += 2
		}

		// Write decoded bytes
		if decodedIdx > 0 {
			_, writeErr := dst.Write(decodedBuf[:decodedIdx])
			if writeErr != nil {
				// Save remaining data
				f.buffer = f.buffer[processedIdx:]
				return totalWritten
			}
			totalWritten += decodedIdx
		}

		// Save any remaining partial pair
		if processedIdx < len(f.buffer) {
			f.buffer = f.buffer[processedIdx:]
		} else {
			f.buffer = f.buffer[:0]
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

// Reset resets the decoder state: it drops a kept half pair and clears the Errors count.
// Reset implements chain.Processor interface.
func (f *Decoder) Reset() {
	f.buffer = f.buffer[:0]
	f.errors = 0
}

// Verify interface compliance
var _ chain.Processor[byte, byte] = (*Decoder)(nil)
