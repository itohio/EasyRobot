// Package line is the crowpanel firmware's serial line reader and command list:
// text lines sent over the board's UART, split into lines without allocating and
// parsed into the commands the firmware runs.
package line

// maxLine is the longest line kept; a longer line is dropped whole.
const maxLine = 64

// LineReader collects serial bytes into complete lines without allocating.
// CR and LF both end a line; empty lines are skipped, so CRLF yields one line.
type LineReader struct {
	buf      [maxLine]byte
	n        int
	overflow bool
}

// Feed adds one byte. When b ends a non-empty line that fit in the buffer,
// Feed returns that line without its terminator and true. The returned slice
// is valid until the next call.
func (r *LineReader) Feed(b byte) ([]byte, bool) {
	if b == '\n' || b == '\r' {
		n, overflow := r.n, r.overflow
		r.n, r.overflow = 0, false
		if overflow || n == 0 {
			return nil, false
		}
		return r.buf[:n], true
	}
	if r.n == len(r.buf) {
		r.overflow = true
		return nil, false
	}
	r.buf[r.n] = b
	r.n++
	return nil, false
}

// Command is what a complete line asks for.
type Command uint8

const (
	// CommandNone is any line that is not a known command; it is ignored.
	CommandNone Command = iota
	// CommandFull draws the half-black test frame with a full update.
	CommandFull
	// CommandProbe reports the BUSY line through a reset, without a refresh.
	CommandProbe
	// CommandRail reports BUSY against its pull-down and panel power.
	CommandRail
	// CommandHiz reports BUSY with panel power off and the panel lines released.
	CommandHiz
	// CommandPins reads the GPIO7 pad back and the GPIO7/GPIO48 pad setup.
	CommandPins
	// CommandBoot powers the panel up from off, pulses RES and samples BUSY.
	CommandBoot
	// CommandEdge runs the boot power-up and times BUSY's edges at 1 ms.
	CommandEdge
	// CommandLong runs the boot power-up and watches BUSY for 30 s.
	CommandLong
	// CommandSoft runs the boot power-up, sends 0x12 at 1 ms and times BUSY.
	CommandSoft
	// CommandSoft0 is CommandSoft without the byte.
	CommandSoft0
	// CommandPon runs the boot power-up, sends 0x04 at 1 ms and times BUSY.
	CommandPon
	// CommandPartial updates the top 40 rows; every fifth call is the full
	// update instead.
	CommandPartial
	// CommandPage draws the example roster page with the full update.
	CommandPage
	// CommandWindow moves the bar into the 80×40 window at 40,184 with the
	// fast partial update.
	CommandWindow
	// CommandMarch steps the bar through x 40, 160 and 280 at y 200 with the
	// fast partial update, one cycle before the answer, then on.
	CommandMarch
	// CommandPath paints one 40×24 mark at (40, 40) and moves it 16 across and
	// 12 down per fast partial update, four steps before the answer, then on.
	CommandPath
)

// Parse maps a complete line to its command.
func Parse(line []byte) Command {
	switch string(line) {
	case "pattern full":
		return CommandFull
	case "pattern partial":
		return CommandPartial
	case "pattern page":
		return CommandPage
	case "pattern window":
		return CommandWindow
	case "pattern march":
		return CommandMarch
	case "pattern path":
		return CommandPath
	case "probe":
		return CommandProbe
	case "rail":
		return CommandRail
	case "hiz":
		return CommandHiz
	case "pins":
		return CommandPins
	case "boot":
		return CommandBoot
	case "edge":
		return CommandEdge
	case "long":
		return CommandLong
	case "soft":
		return CommandSoft
	case "soft0":
		return CommandSoft0
	case "pon":
		return CommandPon
	}
	return CommandNone
}
