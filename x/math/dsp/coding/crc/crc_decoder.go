package crc

import (
	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Decoder implements CRC (Cyclic Redundancy Check) decoding at the byte level.
// It implements the chain.Processor[byte, byte] interface for composability.
// CRC provides error detection but not error correction.
//
// One Process call decodes one frame: everything src holds is the data followed by its CRC (what Encoder writes).
// Decoder checks the CRC before it delivers anything: the data is written to dst only when the CRC matches. A frame
// that does not match, or is shorter than the CRC, writes nothing, Process returns 0 and Errors counts it. A stream
// of several frames, or one that may hold garbage, needs a length to find the frame ends: see FrameDecoder.
type Decoder struct {
	algorithm
	dataBuf []byte // The frame read so far (data and CRC); kept between calls so Process allocates nothing once warm
	errors  int    // Frames refused: CRC mismatch or shorter than the CRC
}

// NewDecoder creates a new CRC-32 decoder (default, most common).
func NewDecoder() *Decoder {
	return NewDecoderReflectedWith(CRC32Polynomial, CRC32Initial, CRC32XOROut, CRC32Width)
}

// NewDecoderCRC8 creates a new CRC-8 decoder.
func NewDecoderCRC8() *Decoder {
	return NewDecoderWith(CRC8Polynomial, CRC8Initial, CRC8XOROut, CRC8Width)
}

// NewDecoderCRC16 creates a new CRC-16 decoder.
func NewDecoderCRC16() *Decoder {
	return NewDecoderWith(CRC16Polynomial, CRC16Initial, CRC16XOROut, CRC16Width)
}

// NewDecoderCRC32 creates a new CRC-32 decoder.
func NewDecoderCRC32() *Decoder {
	return NewDecoderReflectedWith(CRC32Polynomial, CRC32Initial, CRC32XOROut, CRC32Width)
}

// NewDecoderWith creates a new CRC decoder for the parameters of NewEncoderWith (refin = refout = false).
func NewDecoderWith(polynomial, initial, xorOut uint32, width int) *Decoder {
	d := &Decoder{}
	d.init(polynomial, initial, xorOut, width, false)
	return d
}

// NewDecoderReflectedWith creates a new CRC decoder for the parameters of NewEncoderReflectedWith (refin = refout = true).
func NewDecoderReflectedWith(polynomial, initial, xorOut uint32, width int) *Decoder {
	d := &Decoder{}
	d.init(polynomial, initial, xorOut, width, true)
	return d
}

// Errors returns the number of frames Process has refused since NewDecoder or the last Reset: a frame whose CRC did
// not match, or a non-empty input shorter than the CRC. An empty input is not a frame and is not counted.
func (c *Decoder) Errors() int { return c.errors }

// Process processes a CRC-encoded frame to its data bytes (data only, CRC removed).
// Reads from buffer.Reader[byte] and writes to buffer.Writer[byte].
// It reads src to its end, checks the CRC, and only then writes the data to dst, so a frame that fails the check is
// never delivered: it returns 0, writes nothing and is counted by Errors. On success it returns the number of data
// bytes dst took.
// If dst is nil, calculates and returns the theoretical maximum output size.
// Process implements chain.Processor[byte, byte] interface.
func (c *Decoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	// Small buffer for reading chunks. Heap allocated once per call because it is passed to the interface src.
	var srcBuf [256]byte
	crcBytes := c.width / 8

	// If dst is nil, calculate and return size
	if dst == nil {
		totalRead := 0
		for {
			n, err := src.Read(srcBuf[:])
			totalRead += n
			if err != nil {
				break
			}
		}
		if totalRead < crcBytes {
			return 0
		}
		return totalRead - crcBytes
	}

	// Read the whole frame: the CRC is the last crcBytes, and is known to be the last only at the end.
	frame := c.dataBuf[:0]
	for {
		n, err := src.Read(srcBuf[:])
		frame = append(frame, srcBuf[:n]...)
		if err != nil {
			break
		}
	}
	c.dataBuf = frame

	if len(frame) == 0 {
		return 0
	}
	if len(frame) < crcBytes {
		c.errors++
		return 0
	}
	data, crc := frame[:len(frame)-crcBytes], frame[len(frame)-crcBytes:]
	if c.extractCRC(crc) != c.calculateCRC(data) {
		c.errors++
		return 0
	}
	if len(data) == 0 {
		return 0
	}
	written, _ := dst.Write(data)
	return written
}

// calculateCRC calculates the CRC value for the given data.
func (c *Decoder) calculateCRC(data []byte) uint32 {
	return c.sum(data)
}

// Reset resets the decoder state: it drops what is kept from the last call and clears the Errors count.
// Reset implements chain.Processor interface.
func (c *Decoder) Reset() {
	c.dataBuf = c.dataBuf[:0]
	c.errors = 0
}

// Width returns the CRC width in bits.
func (c *Decoder) Width() int {
	return c.width
}

// Verify interface compliance
var _ chain.Processor[byte, byte] = (*Decoder)(nil)
