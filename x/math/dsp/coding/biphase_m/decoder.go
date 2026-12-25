package biphase_m

import (
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
	"github.com/itohio/EasyRobot/x/math/dsp/coding/internal/scratch"
)

// Decoder implements FM0 (bi-phase-space) decoding.
// It implements the chain.Processor[byte, byte] interface for composability.
// Decodes FM0-encoded bytes back to original bytes.
// The code is FM0, also called bi-phase-space: the level toggles at every bit boundary, and a 0 adds a second toggle
// in the middle of the bit; a 1 has none. Despite the package name and the "Differential Manchester" of older
// comments this is not Biphase-M (mark: the mid-bit toggle is on a 1) and not IEEE 802.5 differential Manchester
// (which always toggles mid-bit). Package biphase_i implements the same code: the two packages currently produce
// identical output.
// Each 2 input bytes produce 1 output byte (2 bytes -> 1 byte).
type Decoder struct {
	// Scratch kept between calls so that Process allocates nothing once warm: the bytes read and the bytes
	// made from them. A Decoder keeps state and is not for concurrent use.
	srcBuf    [256]byte
	outBuf    []byte
	lastState bool   // Last input state (for detecting transitions)
	buffer    []byte // Buffer for partial bytes
}

// NewDecoder creates a new FM0 (bi-phase-space) decoder.
func NewDecoder() *Decoder {
	return &Decoder{
		lastState: false,
	}
}

// Process processes FM0-encoded bytes to original bytes.
// Reads from buffer.Reader[byte] and writes to buffer.Writer[byte].
// Each 2 input bytes produce 1 output byte.
// If dst is nil, calculates and returns the theoretical maximum output size.
// Process implements chain.Processor[byte, byte] interface.
func (d *Decoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	totalWritten := 0
	var readErr error

	// If dst is nil, calculate and return size
	if dst == nil {
		totalRead := len(d.buffer)
		for readErr == nil {
			read, err := src.Read(d.srcBuf[:])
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
		return (totalRead + 1) / 2
	}

	// Process bytes incrementally
	for readErr == nil {
		read, err := src.Read(d.srcBuf[:])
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
		combinedSize := len(d.buffer) + read
		if cap(d.buffer) < combinedSize {
			combined := make([]byte, combinedSize, combinedSize*2)
			copy(combined, d.buffer)
			copy(combined[len(d.buffer):], d.srcBuf[:read])
			d.buffer = combined
		} else {
			oldLen := len(d.buffer)
			d.buffer = d.buffer[:combinedSize]
			copy(d.buffer[oldLen:], d.srcBuf[:read])
		}

		// Process complete pairs (2 bytes = 8 bit periods -> 1 output byte)
		processedIdx := 0
		decodedBuf := scratch.Bytes(&d.outBuf, len(d.buffer)/2)
		decodedIdx := 0

		for processedIdx+2 <= len(d.buffer) {
			byte1 := d.buffer[processedIdx]
			byte2 := d.buffer[processedIdx+1]
			var decodedByte byte

			// Process 8 bit periods (16 bits total)
			for period := 0; period < 8; period++ {
				// Each period has 2 bits: first half and second half
				bitIdx := period * 2
				byteIdx := bitIdx / 8
				bitPos := 7 - (bitIdx % 8)

				var firstHalf, secondHalf bool
				if byteIdx == 0 {
					firstHalf = (byte1>>bitPos)&1 == 1
					bitPos--
					if bitPos < 0 {
						bitPos = 7
						byteIdx = 1
					}
					secondHalf = (byte1>>bitPos)&1 == 1
				} else {
					firstHalf = (byte2>>bitPos)&1 == 1
					bitPos--
					if bitPos < 0 {
						bitPos = 7
					}
					secondHalf = (byte2>>bitPos)&1 == 1
				}

				// Detect transition at start (always present in Differential Manchester)
				d.lastState = firstHalf

				// Detect transition in middle
				middleTransition := secondHalf != d.lastState
				d.lastState = secondHalf

				// '0' = transition in middle, '1' = no transition in middle
				decodedBit := byte(0)
				if !middleTransition {
					decodedBit = 1
				}

				decodedByte |= (decodedBit << (7 - period))
			}

			if decodedIdx < len(decodedBuf) {
				decodedBuf[decodedIdx] = decodedByte
				decodedIdx++
			}
			processedIdx += 2
		}

		// Write decoded bytes
		if decodedIdx > 0 {
			_, writeErr := dst.Write(decodedBuf[:decodedIdx])
			if writeErr != nil {
				d.buffer = d.buffer[processedIdx:]
				return totalWritten
			}
			totalWritten += decodedIdx
		}

		// Save any remaining partial pair
		if processedIdx < len(d.buffer) {
			d.buffer = d.buffer[processedIdx:]
		} else {
			d.buffer = d.buffer[:0]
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

// Reset resets the decoder state.
// Reset implements chain.Processor interface.
func (d *Decoder) Reset() {
	d.lastState = false
	d.buffer = d.buffer[:0]
}

// Verify interface compliance
var _ chain.Processor[byte, byte] = (*Decoder)(nil)
