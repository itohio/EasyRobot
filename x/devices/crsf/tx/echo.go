package tx

import "github.com/itohio/EasyRobot/x/devices/crsf"

// EchoReplay is the capacity EchoFilter.Filter needs beyond len(in) to stay
// allocation-free: when the echo diverges after fewer than this many matching
// bytes, the matched bytes are handed back to the parser, because they may
// have been the start of a module frame that merely resembled our own.
const EchoReplay = 3

// EchoFilter drops the echo of our own bytes on a half-duplex (single-wire)
// link: every byte written comes back on RX. Register each frame written with
// Expect, then pass what is read through Filter. It expects the written bytes
// in order, across read chunks, and chains frames written before the previous
// echo finished. A diverging byte ends the expectation (the rest of the echo
// was lost); stray echo tails reach the parser as garbage it resyncs over.
// The zero value is ready; it is not safe for concurrent use.
type EchoFilter struct {
	buf     [2 * crsf.MaxFrameSize]byte
	n, pos  int
	dropped uint32 // bytes recognised as echo so far
}

// Expect registers a written frame (at most crsf.MaxFrameSize bytes).
func (e *EchoFilter) Expect(frame []byte) {
	pending := e.n - e.pos
	if pending+len(frame) > len(e.buf) {
		pending = 0 // too far behind: forget the older echo
	}
	copy(e.buf[:], e.buf[e.n-pending:e.n])
	e.n = pending + copy(e.buf[pending:], frame)
	e.pos = 0
}

// Reset forgets any pending echo. It keeps the Dropped count.
func (e *EchoFilter) Reset() { e.n, e.pos = 0, 0 }

// Pending reports bytes of echo still expected.
func (e *EchoFilter) Pending() int { return e.n - e.pos }

// Dropped is the number of bytes taken for echo so far.
func (e *EchoFilter) Dropped() uint32 { return e.dropped }

// Filter appends the bytes of in that are not echo to out and returns out.
// out needs capacity len(in)+EchoReplay to stay allocation-free.
func (e *EchoFilter) Filter(out, in []byte) []byte {
	for _, b := range in {
		if e.pos < e.n {
			if b == e.buf[e.pos] {
				e.pos++
				e.dropped++
				if e.pos == e.n {
					e.Reset()
				}
				continue
			}
			if e.pos < EchoReplay {
				out = append(out, e.buf[:e.pos]...)
				e.dropped -= uint32(e.pos)
			}
			e.Reset()
		}
		out = append(out, b)
	}
	return out
}
