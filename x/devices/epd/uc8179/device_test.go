package uc8179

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
// The auto-sequence refresh (0x17) holds it low for 3000 reads.
var activeLow = map[byte]int{0x17: 3000}

// gcTable is one 42-byte GC full-update table as the vendor example writes
// it: 01 a 0A b 00 01 01, then zeros.
func gcTable(a, b byte) []byte {
	t := make([]byte, 42)
	copy(t, []byte{0x01, a, 0x0A, b, 0x00, 0x01, 0x01})
	return t
}

// fullUpdate is the byte stream `pattern full` must send after the reset:
// the vendor init, both frames (data checked separately), the five GC tables
// and the auto-sequence refresh, then deep sleep.
var fullUpdate = []struct {
	cmd  byte
	data []byte
}{
	{0x00, []byte{0x3F, 0x4D}},
	{0x01, []byte{0x03, 0x10, 0x3F, 0x3F, 0x03}},
	{0x06, []byte{0x96, 0x96, 0x29}},
	{0x30, []byte{0x09}},
	{0x61, []byte{0x01, 0x90, 0x01, 0x2C}},
	{0x82, []byte{0x05}},
	{0x50, []byte{0x97}},
	{0x60, []byte{0x22}},
	{0xE3, []byte{0x88}},
	{0x10, nil}, // old frame, all white
	{0x13, nil}, // new frame, half black
	{0x20, gcTable(0x14, 0x14)},
	{0x21, gcTable(0x54, 0x94)},
	{0x22, gcTable(0x54, 0x94)},
	{0x23, gcTable(0x94, 0x54)},
	{0x24, gcTable(0x94, 0x54)},
	{0x17, []byte{0xA5}},
	{0x07, []byte{0xA5}},
}

func fullUpdateCmds() []byte {
	cmds := make([]byte, len(fullUpdate))
	for i, c := range fullUpdate {
		cmds[i] = c.cmd
	}
	return cmds
}

func TestFullFrameSequence(t *testing.T) {
	d, w := newDisplay(t, 0)
	w.lowAfter = activeLow
	lowMs, err := d.FullFrame(halfBlackRow)
	if err != nil {
		t.Fatal(err)
	}
	if lowMs != 3000 {
		t.Fatalf("refresh low for %d ms, want 3000", lowMs)
	}
	if len(w.cmds) != len(fullUpdate) {
		t.Fatalf("commands % X, want % X", w.cmds, fullUpdateCmds())
	}
	for i, c := range fullUpdate {
		if w.cmds[i] != c.cmd {
			t.Fatalf("command %d = %#02x, want %#02x (all: % X)", i, w.cmds[i], c.cmd, w.cmds)
		}
		switch c.cmd {
		case 0x10:
			checkWhiteFrame(t, w.data[i])
		case 0x13:
			checkHalfFrame(t, c.cmd, w.data[i])
		default:
			if !bytes.Equal(w.data[i], c.data) {
				t.Fatalf("command %#02x data % X, want % X", c.cmd, w.data[i], c.data)
			}
		}
	}
}

func checkWhiteFrame(t *testing.T, ram []byte) {
	t.Helper()
	if len(ram) != RowBytes*Height {
		t.Fatalf("old frame got %d bytes, want %d", len(ram), RowBytes*Height)
	}
	for i, b := range ram {
		if b != 0xFF {
			t.Fatalf("old frame byte %d = %#02x, want 0xff (white)", i, b)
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
	_, err := d.FullFrame(halfBlackRow)
	if !errors.Is(err, ErrBusy) {
		t.Fatalf("err = %v, want ErrBusy", err)
	}
	if len(w.cmds) != 0 {
		t.Fatalf("commands % X, want none while BUSY is low", w.cmds)
	}
}

func TestFullFrameFailsWhenRefreshNeverPullsBusy(t *testing.T) {
	d, w := newDisplay(t, -1) // BUSY high forever: the refresh never runs
	lowMs, err := d.FullFrame(halfBlackRow)
	if !errors.Is(err, ErrBusy) || lowMs != 0 {
		t.Fatalf("low %d ms, err = %v; want 0 and ErrBusy", lowMs, err)
	}
	if want := fullUpdateCmds(); !bytes.Equal(w.cmds, want) {
		t.Fatalf("commands % X, want % X: deep sleep follows a failed refresh", w.cmds, want)
	}
}

func TestAppendFull(t *testing.T) {
	if got := string(AppendFull(nil, 3150, nil)); got != "ok full low_ms=3150\n" {
		t.Fatalf("ok answer %q", got)
	}
	if got := string(AppendFull(nil, 0, ErrBusy)); got != "err busy low_ms=0\n" {
		t.Fatalf("busy answer %q", got)
	}
}

// postResetLowReads is how many BUSY reads stay low after the RES release in
// the fake: the controller's own reset busy (about 1 ms on the board).
const postResetLowReads = 2

// bootFullFrameBoard wires a fake panel whose BUSY is low for a moment after
// the RES release and while a command runs. It records the BUSY level read
// last before the first SPI byte and when that byte went out.
func bootFullFrameBoard(t *testing.T, afterRes int) (*bootBoard, Boot, *SSD1683, *wire, *time.Duration, *bool) {
	b, boot := newBootBoard(func(time.Duration, bool) bool { return true })
	d, w := newDisplay(t, 0)
	w.lowAfter = activeLow
	d.Delay = boot.Delay
	reset := boot.Reset
	boot.Reset = pin{func(v bool) {
		if v {
			reset.High()
			w.lowLeft = afterRes
		} else {
			reset.Low()
		}
	}}
	lastRead := false
	busy := getter(func() bool {
		lastRead = busyPin{w}.Get()
		return lastRead
	})
	boot.Busy, d.Busy = busy, busy
	firstCmdAt := time.Duration(-1)
	firstAfterHigh := false
	spi := d.SPI
	d.SPI = txHook{spi, func() {
		if firstCmdAt < 0 {
			firstCmdAt = b.now - b.resHighAt
			firstAfterHigh = lastRead
			if !b.resPulsed || len(b.restores) != 1 {
				t.Fatalf("first SPI byte before the power-up: pulsed %v, restores %v", b.resPulsed, b.restores)
			}
		}
	}}
	return b, boot, d, w, &firstCmdAt, &firstAfterHigh
}

// TestBootFullFrame checks the order of the whole `pattern full`: power-up
// from off with RES held low, the RES pulse, the SPI routing restored, then
// the first command only after BUSY has read high (idle).
func TestBootFullFrame(t *testing.T) {
	b, boot, d, w, firstCmdAt, firstAfterHigh := bootFullFrameBoard(t, postResetLowReads)
	if _, err := boot.FullFrame(d, halfBlackRow); err != nil {
		t.Fatal(err)
	}
	if !*firstAfterHigh || *firstCmdAt < postResetLowReads*time.Millisecond {
		t.Fatalf("first command at %v after RES, after a high read %v; want after the reset busy ends",
			*firstCmdAt, *firstAfterHigh)
	}
	if w.cmds[0] != cmdPanelSetting || w.cmds[len(w.cmds)-1] != cmdDeepSleep {
		t.Fatalf("commands % X, want panel setting first and deep sleep last", w.cmds)
	}
	if !b.powered || b.resLow || !w.cs {
		t.Fatalf("ended with power %v, RES low %v, CS high %v", b.powered, b.resLow, w.cs)
	}
}

func TestBootFullFrameSendsNothingWhenResetBusyNeverEnds(t *testing.T) {
	_, boot, d, w, _, _ := bootFullFrameBoard(t, 1_000_000)
	if _, err := boot.FullFrame(d, halfBlackRow); !errors.Is(err, ErrBusy) {
		t.Fatalf("err = %v, want ErrBusy", err)
	}
	if len(w.cmds) != 0 {
		t.Fatalf("commands % X, want none", w.cmds)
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

// getter is an input pin that calls a function.
type getter func() bool

func (g getter) Get() bool { return g() }

// halfBlackRow fills one row of the test frame: the left 200 columns black, the
// right 200 white.
func halfBlackRow(_ int, dst []byte) {
	half := RowBytes / 2
	for i := range dst[:half] {
		dst[i] = 0x00
	}
	for i := range dst[half:] {
		dst[half+i] = 0xFF
	}
}
