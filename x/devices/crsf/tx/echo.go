package tx

import "github.com/itohio/EasyRobot/x/devices/crsf"

// echoReplay: when the echo diverges after fewer than this many matching
// bytes, the matched bytes are handed back to the parser, because they may
// have been the start of a module frame that merely resembled our own.
const echoReplay = 3

// echoFilter drops the echo of our own bytes on a half-duplex (single-wire)
// link: every byte written comes back on RX. It expects the written bytes in
// order, across read chunks, and chains frames written before the previous
// echo finished. A diverging byte ends the expectation (the rest of the echo
// was lost); stray echo tails reach the parser as garbage it resyncs over.
type echoFilter struct {
	buf     [2 * crsf.MaxFrameSize]byte
	n, pos  int
	dropped uint32 // bytes recognised as echo so far
}

// expect registers a written frame.
func (e *echoFilter) expect(frame []byte) {
	pending := e.n - e.pos
	if pending+len(frame) > len(e.buf) {
		pending = 0 // too far behind: forget the older echo
	}
	copy(e.buf[:], e.buf[e.n-pending:e.n])
	e.n = pending + copy(e.buf[pending:], frame)
	e.pos = 0
}

// reset forgets any pending echo.
func (e *echoFilter) reset() { e.n, e.pos = 0, 0 }

// pending reports bytes of echo still expected.
func (e *echoFilter) pending() int { return e.n - e.pos }

// filter appends the bytes of in that are not echo to out and returns out.
// out needs capacity len(in)+echoReplay to stay allocation-free.
func (e *echoFilter) filter(out, in []byte) []byte {
	for _, b := range in {
		if e.pos < e.n {
			if b == e.buf[e.pos] {
				e.pos++
				e.dropped++
				if e.pos == e.n {
					e.reset()
				}
				continue
			}
			if e.pos < echoReplay {
				out = append(out, e.buf[:e.pos]...)
				e.dropped -= uint32(e.pos)
			}
			e.reset()
		}
		out = append(out, b)
	}
	return out
}
