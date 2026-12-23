package crsf

// Parser extracts frames from a byte stream delivered in arbitrary chunks. It
// holds at most one frame (MaxFrameSize bytes) and resynchronises on garbage,
// a bad length or a bad CRC by restarting at the next sync byte already
// buffered. It never allocates.
//
// Usage:
//
//	for {
//		n, ok := p.Feed(data)
//		data = data[n:]
//		if !ok {
//			break // all of data consumed
//		}
//		handle(p.Frame())
//	}
//
// The zero value is ready to use.
type Parser struct {
	buf     [MaxFrameSize]byte
	n       int // bytes buffered
	ready   int // length of the complete frame at buf[0:ready], 0 if none
	dropped uint32
	badCRC  uint32
}

// isSyncByte reports whether b may start a frame: 0xC8 (serial sync), 0xEA
// (handset), 0xEE (TX module) or 0xEC (receiver). Other device addresses are
// not used as serial sync bytes by ExpressLRS; accepting them (the broadcast
// address 0x00 above all) makes garbage look like frame starts.
func isSyncByte(b byte) bool {
	switch Address(b) {
	case AddrFlightController, AddrRemoteControl, AddrTransmitter, AddrReceiver:
		return true
	}
	return false
}

// Feed consumes bytes from data until a frame is complete or data is
// exhausted. It returns the number of bytes consumed and whether a complete
// frame is available through Frame and Raw. The frame stays valid until the
// next call to Feed or Reset. Frames already buffered after a resync are
// returned before more input is consumed, so callers must loop until ok is
// false.
func (p *Parser) Feed(data []byte) (consumed int, ok bool) {
	if p.ready > 0 {
		p.discard(p.ready)
		p.ready = 0
	}
	if p.settle() {
		return 0, true
	}
	for i, b := range data {
		p.buf[p.n] = b
		p.n++
		if p.settle() {
			return i + 1, true
		}
	}
	return len(data), false
}

// Frame returns the frame completed by the last Feed as a view: Payload
// aliases the parser's buffer. It is the zero Frame when none is ready.
func (p *Parser) Frame() Frame {
	if p.ready == 0 {
		return Frame{}
	}
	return Frame{Type: Type(p.buf[2]), Payload: p.buf[3 : p.ready-1 : p.ready-1]}
}

// Raw returns the complete frame bytes (sync .. CRC) completed by the last
// Feed, nil if none. It aliases the parser's buffer.
func (p *Parser) Raw() []byte {
	if p.ready == 0 {
		return nil
	}
	return p.buf[:p.ready]
}

// Reset drops all buffered bytes.
func (p *Parser) Reset() {
	p.n, p.ready = 0, 0
}

// Dropped counts bytes skipped while resynchronising.
func (p *Parser) Dropped() uint32 { return p.dropped }

// BadCRC counts candidate frames rejected for their CRC.
func (p *Parser) BadCRC() uint32 { return p.badCRC }

// settle advances over buffered bytes; it reports whether buf starts with a
// complete, valid frame. It never leaves more than MaxFrameSize-1 bytes
// buffered without a frame, so the next byte always fits.
func (p *Parser) settle() bool {
	for p.n > 0 {
		if !isSyncByte(p.buf[0]) {
			p.skip()
			continue
		}
		if p.n < 2 {
			return false
		}
		size := int(p.buf[1])
		if size < minLengthByte || size > maxLengthByte {
			p.skip()
			continue
		}
		total := size + 2
		if p.n < total {
			return false
		}
		if CRC8(p.buf[2:total-1]) != p.buf[total-1] {
			p.badCRC++
			p.skip()
			continue
		}
		p.ready = total
		return true
	}
	return false
}

// skip drops the first byte and everything up to the next sync byte.
func (p *Parser) skip() {
	i := 1
	for i < p.n && !isSyncByte(p.buf[i]) {
		i++
	}
	p.dropped += uint32(i)
	p.discard(i)
}

func (p *Parser) discard(k int) {
	copy(p.buf[:], p.buf[k:p.n])
	p.n -= k
}
