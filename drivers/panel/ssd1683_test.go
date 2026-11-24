package panel

import (
	"bytes"
	"errors"
	"testing"
	"time"
)

// wire records what the controller would see: each command with the data
// bytes that follow it, and whether CS was low for every byte.
type wire struct {
	t        *testing.T
	dc, cs   bool // levels: true = high
	cmds     []byte
	data     [][]byte
	resetLow bool
	busyFor  int          // BUSY reads high this many more times; -1 = forever
	busyFn   func() bool  // when set, decides BUSY instead of busyFor
	lowAfter map[byte]int // when set, BUSY is active low: a command holds it low this many reads
	lowLeft  int          // reads BUSY stays low for the last command
}

type pin struct {
	set func(bool)
}

func (p pin) High() { p.set(true) }
func (p pin) Low()  { p.set(false) }

type busyPin struct{ w *wire }

func (b busyPin) Get() bool {
	if b.w.busyFn != nil {
		return b.w.busyFn()
	}
	if b.w.lowAfter != nil {
		if b.w.lowLeft > 0 {
			b.w.lowLeft--
			return false
		}
		return true
	}
	if b.w.busyFor < 0 {
		return true
	}
	if b.w.busyFor > 0 {
		b.w.busyFor--
		return true
	}
	return false
}

func (w *wire) Tx(p, _ []byte) error {
	if w.cs {
		w.t.Fatalf("SPI write with CS high")
	}
	if !w.dc {
		for _, c := range p {
			w.cmds = append(w.cmds, c)
			w.data = append(w.data, nil)
			if n, ok := w.lowAfter[c]; ok {
				w.lowLeft = n
			}
		}
		return nil
	}
	if len(w.cmds) == 0 {
		w.t.Fatalf("data before any command")
	}
	last := len(w.data) - 1
	w.data[last] = append(w.data[last], p...)
	return nil
}

func newDisplay(t *testing.T, busyFor int) (*SSD1683, *wire) {
	w := &wire{t: t, cs: true, busyFor: busyFor}
	d := &SSD1683{
		SPI:   w,
		CS:    pin{func(v bool) { w.cs = v }},
		DC:    pin{func(v bool) { w.dc = v }},
		Reset: pin{func(v bool) { w.resetLow = w.resetLow || !v }},
		Busy:  busyPin{w},
		Delay: func(time.Duration) {},
	}
	return d, w
}

// activeLow is this board's BUSY: high when idle, low while a command runs.
// 0x12 holds it low for 4 reads and the refresh for 300.
var activeLow = map[byte]int{cmdSoftReset: 4, cmdActivate: 300}

func TestFullFrameSequence(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.lowAfter = activeLow
	if err := d.FullFrame(HalfBlackRow); err != nil {
		t.Fatal(err)
	}
	want := []struct {
		cmd  byte
		data []byte
	}{
		{cmdSoftReset, nil},
		{cmdUpdateControl1, []byte{0x40, 0x00}},
		{cmdBorder, []byte{0x05}},
		{cmdDataEntry, []byte{0x03}},
		{cmdRAMXRange, []byte{0x00, 49}},
		{cmdRAMYRange, []byte{0x00, 0x00, 0x2B, 0x01}},
		{cmdRAMXCounter, []byte{0x00}},
		{cmdRAMYCounter, []byte{0x00, 0x00}},
		{cmdWriteBW, nil}, // checked below
		{cmdWriteOld, nil},
		{cmdUpdateControl2, []byte{updateFull}},
		{cmdActivate, nil},
		{cmdDeepSleep, []byte{0x01}},
	}
	if len(w.cmds) != len(want) {
		t.Fatalf("commands % X, want %d commands", w.cmds, len(want))
	}
	for i, c := range want {
		if w.cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.cmds[i], c.cmd, w.cmds)
		}
		if c.cmd == cmdWriteBW || c.cmd == cmdWriteOld {
			checkHalfFrame(t, c.cmd, w.data[i])
			continue
		}
		if !bytes.Equal(w.data[i], c.data) {
			t.Fatalf("command %#02x data % X, want % X", c.cmd, w.data[i], c.data)
		}
	}
}

func checkHalfFrame(t *testing.T, cmd byte, ram []byte) {
	t.Helper()
	if len(ram) != RowBytes*Height {
		t.Fatalf("RAM %#02x got %d bytes, want %d", cmd, len(ram), RowBytes*Height)
	}
	for y := range Height {
		row := ram[y*RowBytes : (y+1)*RowBytes]
		for x, b := range row {
			want := byte(0xFF)
			if x < RowBytes/2 {
				want = 0x00
			}
			if b != want {
				t.Fatalf("RAM %#02x row %d byte %d = %#02x, want %#02x", cmd, y, x, b, want)
			}
		}
	}
}

func TestFullFrameFailsWhenBusyStaysLow(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.busyFn = func() bool { return false }
	err := d.FullFrame(HalfBlackRow)
	if !errors.Is(err, ErrBusy) {
		t.Fatalf("err = %v, want ErrBusy", err)
	}
	for _, c := range w.cmds {
		if c == cmdActivate {
			t.Fatal("refresh started although BUSY stayed low")
		}
	}
}

func TestFullFrameSendsFrameWhenBusyNeverPulses(t *testing.T) {
	d, w := newDisplay(t, -1) // BUSY high forever: idle, no low pulse
	if err := d.FullFrame(HalfBlackRow); err != nil {
		t.Fatalf("err = %v, want nil: the pixels were sent", err)
	}
	want := []byte{cmdWriteBW, cmdWriteOld, cmdUpdateControl2, cmdActivate, cmdDeepSleep}
	if got := w.cmds[len(w.cmds)-len(want):]; !bytes.Equal(got, want) {
		t.Fatalf("last commands % X, want % X", got, want)
	}
}

// TestBootFullFrame checks the order of the whole `pattern full`: power-up
// from off with RES held low, the RES pulse, the SPI routing restored, then
// the first command with no BUSY wait before it.
func TestBootFullFrame(t *testing.T) {
	b, boot := newBootBoard(func(time.Duration, bool) bool { return true })
	d, w := newDisplay(t, 0)
	w.lowAfter = activeLow
	d.Delay = boot.Delay
	firstCmdAt := time.Duration(-1)
	spi := d.SPI
	d.SPI = txHook{spi, func() {
		if firstCmdAt < 0 {
			firstCmdAt = b.now - b.resHighAt
			if !b.resPulsed || len(b.restores) != 1 {
				t.Fatalf("first SPI byte before the power-up: pulsed %v, restores %v", b.resPulsed, b.restores)
			}
		}
	}}
	boot.Busy = busyPin{w}
	if err := boot.FullFrame(d, HalfBlackRow); err != nil {
		t.Fatal(err)
	}
	if firstCmdAt != 0 {
		t.Fatalf("first command %v after RES, want 0 (no BUSY wait)", firstCmdAt)
	}
	if w.cmds[0] != cmdSoftReset || w.cmds[len(w.cmds)-1] != cmdDeepSleep {
		t.Fatalf("commands % X, want 0x12 first and deep sleep last", w.cmds)
	}
	if !b.powered || b.resLow || !w.cs {
		t.Fatalf("ended with power %v, RES low %v, CS high %v", b.powered, b.resLow, w.cs)
	}
}

// txHook calls before ahead of every SPI write.
type txHook struct {
	spi    SPI
	before func()
}

func (h txHook) Tx(w, r []byte) error {
	h.before()
	return h.spi.Tx(w, r)
}
