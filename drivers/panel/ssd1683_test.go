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
	busyFor  int         // BUSY reads high this many more times; -1 = forever
	busyFn   func() bool // when set, decides BUSY instead of busyFor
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

func TestFullFrameSequence(t *testing.T) {
	d, w := newDisplay(t, 3)
	if err := d.FullFrame(HalfBlackRow); err != nil {
		t.Fatal(err)
	}
	if !w.resetLow {
		t.Fatal("RES never pulsed low")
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

func TestFullFrameStopsWhenBusyNeverReleases(t *testing.T) {
	d, w := newDisplay(t, -1)
	err := d.FullFrame(HalfBlackRow)
	if !errors.Is(err, ErrBusy) {
		t.Fatalf("err = %v, want ErrBusy", err)
	}
	for _, c := range w.cmds {
		if c == cmdActivate {
			t.Fatal("refresh started although BUSY never released")
		}
	}
}
