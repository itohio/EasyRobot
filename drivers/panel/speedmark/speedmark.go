// Package speedmark is the first board step for speed (PANEL-SPEED-2): one 40x24
// mark moved 8 px at a time with Device.UpdateChanged on a known page, 10 steps in
// ModeFast2 then 10 in ModeFast1, as data and a runner that a test drives against a
// fake bus and cmd/speedmark drives against the board. The datasheet does not say
// that the partial data is window-sized, so the glass decides; this fixes what is
// asked of it and what the log says.
package speedmark

import (
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/ladder"
)

// The mark and its walk: a solid black 40x24 mark at MarkX0, MarkY, moving StepPx
// to the right at each of StepsPerMode steps in each mode, so its left edge goes
// from 24 to 184 over the 20 steps (byte aligned throughout). The panel's refresh
// is clocked at SPIHz, the controller's 10 MHz write limit.
const (
	MarkW        = 40
	MarkH        = 24
	MarkX0       = 24
	MarkY        = 140
	StepPx       = 8
	StepsPerMode = 10
	SPIHz        = uc8179.SPIHzMax
	HoldS        = 3
)

// A Step is one UpdateChanged: the mark goes from X to X+StepPx.
type Step struct {
	N    int // 1 to 20
	Mode uc8179.Mode
	X    int // the mark's left edge before the step
}

// ModeName is the mode as the log writes it.
func ModeName(m uc8179.Mode) string {
	switch m {
	case uc8179.ModeFast2:
		return "fast2"
	case uc8179.ModeFast1:
		return "fast1"
	}
	return "other"
}

// Steps is the walk: ten steps in Fast2, then ten in Fast1.
func Steps() []Step {
	var out []Step
	x := MarkX0
	for n := 1; n <= 2*StepsPerMode; n++ {
		m := uc8179.ModeFast2
		if n > StepsPerMode {
			m = uc8179.ModeFast1
		}
		out = append(out, Step{N: n, Mode: m, X: x})
		x += StepPx
	}
	return out
}

func white(dst []byte) {
	for i := range dst {
		dst[i] = 0xFF
	}
}

// ClearRow is a white row.
func ClearRow(_ int, dst []byte) { white(dst) }

// PageRow fills row y of the known page (bit 1 white): a 1 px grid every 10 px
// (a black row at every y a multiple of 10, a black column at every x a multiple
// of 10) and a corner label in the top left, a black 32x16 block with a white 8x8
// notch (x 8 to 15, y 4 to 11), which no rotation or mirror of the glass leaves
// unchanged.
func PageRow(y int, dst []byte) {
	white(dst)
	if y%10 == 0 {
		for i := range dst {
			dst[i] = 0
		}
		return
	}
	for x := 0; x < uc8179.Width; x += 10 {
		dst[x/8] &^= 0x80 >> (x % 8)
	}
	if y < 16 {
		dst[0], dst[1], dst[2], dst[3] = 0, 0, 0, 0
		if y >= 4 && y < 12 {
			dst[1] = 0xFF
		}
	}
}

// MarkRows is the page with the mark's left edge at x: black over the grid in
// rows MarkY to MarkY+MarkH-1.
func MarkRows(x int) func(y int, dst []byte) {
	return func(y int, dst []byte) {
		PageRow(y, dst)
		if y < MarkY || y >= MarkY+MarkH {
			return
		}
		for px := x; px < x+MarkW; px++ {
			dst[px/8] &^= 0x80 >> (px % 8)
		}
	}
}

// Env is what the run needs from the board, or from a fake of it.
type Env struct {
	Device *uc8179.Device
	Boot   *uc8179.Boot
	Bytes  func() int        // bytes sent on the bus so far, commands included
	Say    func(line []byte) // one log line, newline included
	Hold   func(seconds int) // wait, for the camera
	Ms     func() uint32     // milliseconds since the run began
}

// Result is what a run did, for a test: the BUSY low time and bus bytes of each
// UpdateChanged, and whether the guard stopped it.
type Result struct {
	LowMs   [2 * StepsPerMode]int
	Bytes   [2 * StepsPerMode]int
	Done    int // steps completed
	Aborted bool
}

// Run does the whole thing: a full clear; the known page with the mark at its
// start; the steps in Fast2 with a Hold; the steps in Fast1 with a Hold; a final
// full clear; `speedmark done`. The guard (ladder.DriveAborts, an error or over
// 2000 ms) stops it at the first bad answer: it prints `speedmark abort step=N
// low_ms=L`, skips the rest, does one full clear and prints `speedmark done`.
func Run(e Env) (r Result) {
	clearAndStop := func() {
		e.Device.ResetUpdates()
		e.Boot.FullFrame(e.Device, ClearRow)
		e.Say(append(appendMs(nil, "speedmark done", e.Ms()), '\n'))
	}
	full := func(what string, row func(y int, dst []byte)) bool {
		e.Device.ResetUpdates()
		low, err := e.Boot.FullFrame(e.Device, row)
		line := append([]byte("speedmark "), what...)
		line = append(line, " low_ms="...)
		line = appendUint(line, uint(low))
		if err != nil {
			line = append(line, " err=busy"...)
		}
		e.Say(append(line, '\n'))
		if ladder.DriveAborts(low, err) {
			e.Say(appendAbort(nil, what, low))
			clearAndStop()
			r.Aborted = true
			return false
		}
		return true
	}
	if !full("clear", ClearRow) || !full("page", MarkRows(MarkX0)) {
		return r
	}
	if err := e.Device.Configure(uc8179.Config{Mode: uc8179.ModeFast2, SPIHz: SPIHz}); err != nil {
		e.Say(append(append([]byte("speedmark abort configure err="), err.Error()...), '\n'))
		clearAndStop()
		r.Aborted = true
		return r
	}
	for _, s := range Steps() {
		if s.N == StepsPerMode+1 {
			e.Say(appendHold(nil, e.Ms()))
			e.Hold(HoldS)
			if err := e.Device.SetMode(uc8179.ModeFast1); err != nil {
				e.Say(append(append([]byte("speedmark abort setmode err="), err.Error()...), '\n'))
				clearAndStop()
				r.Aborted = true
				return r
			}
		}
		b0 := e.Bytes()
		t0 := e.Ms()
		low, err := e.Device.UpdateChanged(MarkRows(s.X), MarkRows(s.X+StepPx))
		n := e.Bytes() - b0
		r.LowMs[s.N-1], r.Bytes[s.N-1] = low, n
		e.Say(appendStep(nil, s, n, low, t0, err))
		if ladder.DriveAborts(low, err) {
			e.Say(appendAbortStep(nil, s.N, low))
			clearAndStop()
			r.Aborted = true
			return r
		}
		r.Done = s.N
	}
	e.Say(appendHold(nil, e.Ms()))
	e.Hold(HoldS)
	clearAndStop()
	return r
}

func appendUint(dst []byte, v uint) []byte {
	var b [10]byte
	i := len(b)
	for {
		i--
		b[i] = byte('0' + v%10)
		v /= 10
		if v == 0 {
			break
		}
	}
	return append(dst, b[i:]...)
}

func appendMs(dst []byte, s string, t uint32) []byte {
	dst = append(dst, s...)
	dst = append(dst, " t="...)
	return appendUint(dst, uint(t))
}

// appendStep is `speedmark step=N mode=fast2 x=24 bytes=552 low_ms=83 t=<ms>`, or
// with an error `err busy speedmark step=N …`.
func appendStep(dst []byte, s Step, bytes, low int, t uint32, err error) []byte {
	if err != nil {
		dst = append(dst, "err busy "...)
	}
	dst = append(dst, "speedmark step="...)
	dst = appendUint(dst, uint(s.N))
	dst = append(dst, " mode="...)
	dst = append(dst, ModeName(s.Mode)...)
	dst = append(dst, " x="...)
	dst = appendUint(dst, uint(s.X))
	dst = append(dst, " bytes="...)
	dst = appendUint(dst, uint(bytes))
	dst = append(dst, " low_ms="...)
	dst = appendUint(dst, uint(low))
	dst = append(dst, " t="...)
	dst = appendUint(dst, uint(t))
	return append(dst, '\n')
}

func appendHold(dst []byte, t uint32) []byte {
	dst = append(dst, "speedmark hold s="...)
	dst = appendUint(dst, HoldS)
	dst = append(dst, " t="...)
	dst = appendUint(dst, uint(t))
	return append(dst, '\n')
}

func appendAbort(dst []byte, what string, low int) []byte {
	dst = append(dst, "speedmark abort "...)
	dst = append(dst, what...)
	dst = append(dst, " low_ms="...)
	dst = appendUint(dst, uint(low))
	return append(dst, '\n')
}

func appendAbortStep(dst []byte, n, low int) []byte {
	dst = append(dst, "speedmark abort step="...)
	dst = appendUint(dst, uint(n))
	dst = append(dst, " low_ms="...)
	dst = appendUint(dst, uint(low))
	return append(dst, '\n')
}

// CountSPI counts the bytes a device sends on its bus and passes the rest
// through, including SetBaudRate when the bus has it.
type CountSPI struct {
	Inner interface{ Tx(w, r []byte) error }
	Bytes int
}

// Tx counts and passes on.
func (c *CountSPI) Tx(w, r []byte) error {
	c.Bytes += len(w)
	return c.Inner.Tx(w, r)
}

// SetBaudRate forwards to the bus; a bus without it refuses anything but the
// clock it has, as Device.SetSPIHz does for a bus of its own.
func (c *CountSPI) SetBaudRate(hz uint32) error {
	if s, ok := c.Inner.(interface{ SetBaudRate(uint32) error }); ok {
		return s.SetBaudRate(hz)
	}
	return uc8179.ErrSPIClockFixed
}
