package crc

import (
	"io"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Encoder implements CRC (Cyclic Redundancy Check) encoding at the byte level.
// It implements the chain.Processor[byte, byte] interface for composability.
// CRC provides error detection but not error correction.
// Encodes data by appending CRC bytes (data + CRC).
type Encoder struct {
	algorithm
}

// CRC polynomial constants, in the normal form of the RevEng catalogue (the check value is the CRC of "123456789")
const (
	// CRC-8
	CRC8Polynomial = 0x07
	CRC8Initial    = 0x00
	CRC8XOROut     = 0x00
	CRC8Width      = 8
	CRC8TableSize  = 256

	// CRC-16 (CCITT)
	CRC16Polynomial = 0x1021
	CRC16Initial    = 0xFFFF
	CRC16XOROut     = 0x0000
	CRC16Width      = 16
	CRC16TableSize  = 256

	// CRC-32 (IEEE 802.3)
	CRC32Polynomial = 0x04C11DB7
	CRC32Initial    = 0xFFFFFFFF
	CRC32XOROut     = 0xFFFFFFFF
	CRC32Width      = 32
	CRC32TableSize  = 256
)

// NewEncoder creates a new CRC-32 encoder (default, most common): CRC-32/ISO-HDLC, check value 0xCBF43926.
func NewEncoder() *Encoder {
	return NewEncoderReflectedWith(CRC32Polynomial, CRC32Initial, CRC32XOROut, CRC32Width)
}

// NewEncoderCRC8 creates a new CRC-8 encoder: CRC-8/SMBUS, check value 0xF4.
func NewEncoderCRC8() *Encoder {
	return NewEncoderWith(CRC8Polynomial, CRC8Initial, CRC8XOROut, CRC8Width)
}

// NewEncoderCRC16 creates a new CRC-16 encoder: CRC-16/IBM-3740 (CRC-16/CCITT-FALSE), check value 0x29B1.
func NewEncoderCRC16() *Encoder {
	return NewEncoderWith(CRC16Polynomial, CRC16Initial, CRC16XOROut, CRC16Width)
}

// NewEncoderCRC32 creates a new CRC-32 encoder: CRC-32/ISO-HDLC (IEEE 802.3), check value 0xCBF43926.
func NewEncoderCRC32() *Encoder {
	return NewEncoderReflectedWith(CRC32Polynomial, CRC32Initial, CRC32XOROut, CRC32Width)
}

// NewEncoderWith creates a new CRC encoder with custom parameters in the terms of the RevEng CRC catalogue: polynomial
// in normal form (the x^width term left out), the initial register, the final XOR, and width 8, 16 or 32. The bits of
// each byte are processed MSB first and the register is not reversed at the end (refin = refout = false, like
// CRC-8/SMBUS and CRC-16/IBM-3740). It panics for another width.
func NewEncoderWith(polynomial, initial, xorOut uint32, width int) *Encoder {
	e := &Encoder{}
	e.init(polynomial, initial, xorOut, width, false)
	return e
}

// NewEncoderReflectedWith is NewEncoderWith for the catalogue's refin = refout = true: the bits of each byte are
// processed LSB first and the register is reversed at the end (like CRC-32/ISO-HDLC and CRC-16/KERMIT). The polynomial
// is still given in normal form.
func NewEncoderReflectedWith(polynomial, initial, xorOut uint32, width int) *Encoder {
	e := &Encoder{}
	e.init(polynomial, initial, xorOut, width, true)
	return e
}

// Process processes input bytes to CRC-encoded bytes (data + CRC).
// Reads from buffer.Reader[byte] and writes to buffer.Writer[byte].
// If dst is nil, calculates and returns the theoretical maximum output size.
// Process implements chain.Processor[byte, byte] interface.
func (c *Encoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	// One array for the bytes read and the CRC bytes; it is heap allocated once per call because it is passed to
	// the interfaces src and dst. The encoder holds no state, so it keeps no scratch of its own and stays safe to
	// share.
	var scratch [256 + 4]byte
	srcBuf := scratch[:256]
	crc := c.start // running CRC of the data read so far
	totalRead := 0
	totalWritten := 0
	var readErr error
	crcBytes := c.width / 8

	// Read all available data from source
	for readErr == nil {
		n, err := src.Read(srcBuf)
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

		// If dst is nil, calculate and return size
		if dst == nil {
			if err == io.EOF {
				break
			}
			continue
		}

		// Fold the data into the CRC
		crc = c.update(crc, srcBuf[:n])

		// Write data to destination
		written, writeErr := dst.Write(srcBuf[:n])
		totalWritten += written
		if writeErr != nil || written < n {
			// dst is full: the count is what it took (data only, CRC not appended)
			return totalWritten
		}

		if err == io.EOF {
			break
		}
		if err != nil {
			break
		}
	}

	// Nothing read, nothing to frame: no data and no CRC, and the size is 0.
	if totalRead == 0 {
		return 0
	}

	// If dst was nil, return calculated size
	if dst == nil {
		return totalRead + crcBytes
	}

	// Append the CRC bytes (little-endian)
	crc = c.finish(crc)
	crcData := scratch[256 : 256+crcBytes]
	for i := 0; i < crcBytes; i++ {
		crcData[i] = byte(crc >> (i * 8))
	}
	written, _ := dst.Write(crcData)
	return totalWritten + written
}

// Reset resets the encoder state.
// Reset implements chain.Processor interface.
func (c *Encoder) Reset() {
	// No state to reset (stateless)
}

// Width returns the CRC width in bits.
func (c *Encoder) Width() int {
	return c.width
}

// Verify interface compliance
var _ chain.Processor[byte, byte] = (*Encoder)(nil)
