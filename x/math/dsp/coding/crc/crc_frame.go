package crc

import (
	"errors"

	"github.com/itohio/EasyRobot/x/buffer"
	"github.com/itohio/EasyRobot/x/chain"
)

// Framing. Encoder and Decoder alone frame a whole Process call: the data and its CRC, with no length, so the end of
// a frame is the end of the input. A stream of frames, or one that may hold garbage between them, needs the frame
// ends to be marked. A frame here is
//
//	length   2 bytes, little-endian: the number of payload bytes (1 to MaxFramePayload)
//	payload  length bytes
//	crc      width/8 bytes (1, 2 or 4), little-endian: the CRC of the length bytes and the payload
//
// Encoder.AppendFrame builds one. A FrameDecoder finds frames in a byte stream and delivers a payload only after
// its CRC has matched. A payload has at least one byte: a frame of length 0 would be two zero bytes and a CRC, which
// with a CRC that starts at 0 (CRC-8/SMBUS) is a run of zeros, so every run of zeros would read as frames.

// MaxFramePayload is the longest payload a frame can carry: the length field has 2 bytes.
const MaxFramePayload = 0xFFFF

// frameLenBytes is the size of the length field of a frame.
const frameLenBytes = 2

// ErrPayloadTooLong is returned by AppendFrame for a payload longer than MaxFramePayload.
var ErrPayloadTooLong = errors.New("crc: frame payload longer than MaxFramePayload")

// ErrEmptyPayload is returned by AppendFrame for an empty payload: a frame carries at least one byte.
var ErrEmptyPayload = errors.New("crc: frame payload is empty")

// FrameSize returns the length in bytes of the frame that carries a payload of n bytes: the length field, the payload
// and the CRC.
func (c *Encoder) FrameSize(n int) int { return frameLenBytes + n + c.width/8 }

// AppendFrame appends the frame carrying payload (length, payload, CRC; see the framing description above) to dst
// and returns the extended slice. It returns ErrEmptyPayload for an empty payload and ErrPayloadTooLong for one longer
// than MaxFramePayload, with dst unchanged. It allocates only when dst has to grow.
func (c *Encoder) AppendFrame(dst, payload []byte) ([]byte, error) {
	if len(payload) == 0 {
		return dst, ErrEmptyPayload
	}
	if len(payload) > MaxFramePayload {
		return dst, ErrPayloadTooLong
	}
	hdr := [frameLenBytes]byte{byte(len(payload)), byte(len(payload) >> 8)}
	crc := c.update(c.update(c.start, hdr[:]), payload)
	crc = c.finish(crc)
	dst = append(dst, hdr[:]...)
	dst = append(dst, payload...)
	for i := 0; i < c.width/8; i++ {
		dst = append(dst, byte(crc>>(8*i)))
	}
	return dst, nil
}

// FrameDecoder finds frames in a byte stream and delivers each payload only after its CRC matched. It is made by
// Decoder.FrameDecoder and uses the CRC of that Decoder. It implements chain.Processor[byte, byte], whose output is
// the payloads one after another, and has Feed for a caller that needs the frames apart.
//
// A frame that fails its CRC is never delivered. The decoder then assumes the frame start it tried was not one, drops
// that one byte and looks for the next frame start from the next byte, so a good frame after garbage, or inside a
// corrupt frame, is still found. A length field above the maximum payload is not a frame start either. A false frame
// start whose length is plausible makes the decoder wait for that many bytes before it can reject it: with garbage at
// the end of the data, call Flush.
//
// A FrameDecoder keeps state (the bytes of an incomplete frame) and is not for concurrent use.
type FrameDecoder struct {
	algorithm
	max     int    // the longest payload accepted
	buf     []byte // received bytes not yet part of a delivered frame or dropped
	frames  int
	errors  int
	skipped int
}

// FrameDecoder returns a FrameDecoder for the frames Encoder.AppendFrame makes with the same CRC parameters as c.
// Frames with a payload over maxPayload bytes are not accepted (their length field is treated as garbage), which
// bounds the bytes the decoder holds to maxPayload plus the frame overhead. It panics if maxPayload is not in 1 to
// MaxFramePayload.
func (c *Decoder) FrameDecoder(maxPayload int) *FrameDecoder {
	if maxPayload < 1 || maxPayload > MaxFramePayload {
		panic("crc: FrameDecoder maxPayload must be in 1 to MaxFramePayload")
	}
	f := &FrameDecoder{max: maxPayload}
	f.algorithm = c.algorithm
	return f
}

// Frames returns the number of frames delivered since creation or the last Reset.
func (f *FrameDecoder) Frames() int { return f.frames }

// Errors returns the number of CRC checks that failed since creation or the last Reset. Each failure is one frame
// start tried and rejected; a corrupt frame is retried from its next byte, so it can fail more than once.
func (f *FrameDecoder) Errors() int { return f.errors }

// Skipped returns the number of bytes dropped without being part of a delivered frame (garbage, and the bytes of
// rejected frame starts) since creation or the last Reset.
func (f *FrameDecoder) Skipped() int { return f.skipped }

// Feed adds p to the stream and calls deliver once for each frame completed, in order, with its payload. The payload
// is valid only until deliver returns. A frame whose CRC does not match is not delivered. An incomplete frame at the
// end of p is kept for the next call.
func (f *FrameDecoder) Feed(p []byte, deliver func(payload []byte)) {
	f.buf = append(f.buf, p...)
	f.scan(deliver, false)
}

// Flush declares the end of the stream: it resolves the bytes still kept. A frame hidden behind a false frame start
// that never completed is delivered, and what remains, an incomplete frame or garbage, is dropped and counted by
// Skipped. The decoder is empty afterwards.
func (f *FrameDecoder) Flush(deliver func(payload []byte)) {
	f.scan(deliver, true)
}

// scan delivers the complete, matching frames at the start of f.buf and drops what cannot start one. In final mode
// an incomplete frame is treated as a false start instead of being waited for, and f.buf ends empty.
func (f *FrameDecoder) scan(deliver func(payload []byte), final bool) {
	crcBytes := f.width / 8
	i := 0
	for len(f.buf)-i >= frameLenBytes {
		n := int(f.buf[i]) | int(f.buf[i+1])<<8
		end := i + frameLenBytes + n + crcBytes
		switch {
		case n == 0 || n > f.max:
			// Not a frame start.
		case end > len(f.buf):
			if !final {
				f.buf = f.buf[:copy(f.buf, f.buf[i:])]
				return
			}
		case f.extractCRC(f.buf[i+frameLenBytes+n:end]) == f.sum(f.buf[i:i+frameLenBytes+n]):
			f.frames++
			deliver(f.buf[i+frameLenBytes : i+frameLenBytes+n])
			i = end
			continue
		default:
			f.errors++
		}
		i++
		f.skipped++
	}
	if final {
		f.skipped += len(f.buf) - i
		i = len(f.buf)
	}
	f.buf = f.buf[:copy(f.buf, f.buf[i:])]
}

// Process reads src to its end and writes the payload of every frame it completes to dst, in order, after the
// frame's CRC matched; it returns the number of payload bytes dst took. Frame boundaries are not kept in the output
// (use Feed for that). An incomplete frame at the end of src is kept for the next call. If dst takes less than a
// payload, that rest is lost and the following frames are still consumed but not written. If dst is nil, it reads src
// to its end without decoding and returns the number of bytes it holds with the kept ones, an upper bound of the
// payload bytes: the real size is not known before the CRC is checked.
func (f *FrameDecoder) Process(dst buffer.Writer[byte], src buffer.Reader[byte]) int {
	var srcBuf [256]byte
	if dst == nil {
		total := len(f.buf)
		for {
			n, err := src.Read(srcBuf[:])
			total += n
			if err != nil {
				return total
			}
		}
	}
	written := 0
	full := false
	deliver := func(payload []byte) {
		if full || len(payload) == 0 {
			return
		}
		n, err := dst.Write(payload)
		written += n
		if err != nil || n < len(payload) {
			full = true
		}
	}
	for {
		n, err := src.Read(srcBuf[:])
		if n > 0 {
			f.Feed(srcBuf[:n], deliver)
		}
		if err != nil {
			return written
		}
	}
}

// Reset drops the kept bytes and clears the Frames, Errors and Skipped counts. Reset implements chain.Processor.
func (f *FrameDecoder) Reset() {
	f.buf = f.buf[:0]
	f.frames, f.errors, f.skipped = 0, 0, 0
}

var _ chain.Processor[byte, byte] = (*FrameDecoder)(nil)
