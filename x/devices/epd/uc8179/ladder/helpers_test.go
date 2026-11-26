package ladder

import (
	"testing"
	"time"

	"github.com/itohio/EasyRobot/drivers/panel"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179"
	"github.com/itohio/EasyRobot/x/devices/epd/uc8179/epdtest"
)

// The test board of the ladder's rate probe: the recording wire and the fake
// panel power board of epdtest, wired to the driver's types.

type wire = epdtest.Wire

// newDisplay is a controller on a recording wire with BUSY high for busyFor
// reads (-1: for ever).
func newDisplay(t *testing.T, busyFor int) (*uc8179.Device, *wire) {
	w := epdtest.NewWire(t, busyFor)
	d := &uc8179.Device{
		SPI:   w,
		CS:    epdtest.Pin{Set: func(v bool) { w.CS = v }},
		DC:    epdtest.Pin{Set: func(v bool) { w.DC = v }},
		Reset: epdtest.Pin{Set: func(v bool) { w.ResetLow = w.ResetLow || !v }},
		Busy:  epdtest.BusyPin{W: w},
		Delay: epdtest.NoDelay,
	}
	return d, w
}

// activeLow is this board's BUSY: high when idle, low while a command runs.
// The auto-sequence refresh (0x17) holds it low for 3000 reads.
var activeLow = map[byte]int{0x17: 3000}

// postResetLowReads is how many BUSY reads stay low after the RES release in
// the fake: the controller's own reset busy (about 1 ms on the board).
const postResetLowReads = 2

// bootFullFrameBoard wires a fake panel whose BUSY is low for a moment after
// the RES release and while a command runs. It records the BUSY level read
// last before the first SPI byte and when that byte went out.
func bootFullFrameBoard(t *testing.T, afterRes int) (*epdtest.BootBoard, uc8179.Boot, *uc8179.Device, *wire, *time.Duration, *bool) {
	b, h := epdtest.NewBootBoard(func(time.Duration, bool) bool { return true })
	boot := uc8179.Boot{Lines: h.Lines, Power: h.Power, Reset: h.Reset, Rail: h.Rail, Busy: h.Busy, Restore: h.Restore, Delay: h.Delay}
	d, w := newDisplay(t, 0)
	w.LowAfter = activeLow
	d.Delay = boot.Delay
	reset := boot.Reset
	boot.Reset = epdtest.Pin{Set: func(v bool) {
		if v {
			reset.High()
			w.LowLeft = afterRes
		} else {
			reset.Low()
		}
	}}
	lastRead := false
	busy := epdtest.Getter(func() bool {
		lastRead = epdtest.BusyPin{W: w}.Get()
		return lastRead
	})
	boot.Busy, d.Busy = busy, busy
	firstCmdAt := time.Duration(-1)
	firstAfterHigh := false
	d.SPI = epdtest.TxHook{SPI: d.SPI, Before: func() {
		if firstCmdAt < 0 {
			firstCmdAt = b.Now - b.ResHighAt
			firstAfterHigh = lastRead
			if !b.ResPulsed || len(b.Restores) != 1 {
				t.Fatalf("first SPI byte before the power-up: pulsed %v, restores %v", b.ResPulsed, b.Restores)
			}
		}
	}}
	return b, boot, d, w, &firstCmdAt, &firstAfterHigh
}

// feed pushes s byte by byte and returns the commands of the lines it completes.
func feed(r *panel.LineReader, s string) []panel.Command {
	var got []panel.Command
	for i := range len(s) {
		if line, ok := r.Feed(s[i]); ok {
			got = append(got, panel.Parse(line))
		}
	}
	return got
}
